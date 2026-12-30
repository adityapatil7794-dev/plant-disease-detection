"""Step 2 - train baseline CNN, EfficientNet-B0 and ResNet50.

Usage:
    python src/train.py --arch baseline_cnn
    python src/train.py --arch efficientnet_b0
    python src/train.py --arch resnet50
    python src/train.py --arch efficientnet_b0 --smoke     # quick pipeline check
    python src/train.py --finalize                          # pick best -> models/best_model.pt

Each run writes:
    outputs/metrics/history_<arch>.json
    outputs/checkpoints/<arch>_best.pt / <arch>_last.pt
`--finalize` (also run automatically after training) compares every
checkpoint by validation accuracy and copies the winner to models/best_model.pt.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    BEST_MODEL_PATH,
    DATASET_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    METRICS_DIR,
    MODEL_INFO_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    SEED,
    SPLIT_CSV,
)
from src.models import (  # noqa: E402
    ARCHS,
    backbone_parameters,
    build_model,
    count_params,
    head_parameters,
    set_backbone_trainable,
)
from src.preprocess import PlantDataset, build_transforms  # noqa: E402

CKPT_DIR = OUTPUTS_DIR / "checkpoints"

DEFAULT_CFG = {
    "baseline_cnn": {
        "head_epochs": 8,
        "ft_epochs": 0,
        "head_lr": 1e-3,
        "ft_lr": 1e-4,
        "ft_head_lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 3,
        "batch_size": 32,
    },
    "efficientnet_b0": {
        "head_epochs": 4,
        "ft_epochs": 8,
        "head_lr": 1e-3,
        "ft_lr": 1.5e-4,
        "ft_head_lr": 5e-4,
        "weight_decay": 1e-4,
        "patience": 2,
        "batch_size": 32,
    },
    "resnet50": {
        "head_epochs": 3,
        "ft_epochs": 6,
        "head_lr": 1e-3,
        "ft_lr": 1e-4,
        "ft_head_lr": 5e-4,
        "weight_decay": 1e-4,
        "patience": 2,
        "batch_size": 32,
    },
}


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loaders(df, batch_size: int, num_workers: int, smoke: bool = False):
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if smoke:
        rng = np.random.default_rng(SEED)
        train_df = train_df.sample(n=min(800, len(train_df)), random_state=SEED).reset_index(drop=True)
        val_df = val_df.sample(n=min(200, len(val_df)), random_state=SEED).reset_index(drop=True)

    train_ds = PlantDataset(train_df, build_transforms(train=True))
    val_ds = PlantDataset(val_df, build_transforms(train=False))

    # Handle class imbalance: sample classes ~uniformly during training.
    counts = train_df["label_idx"].value_counts().to_dict()
    sample_w = train_df["label_idx"].map(lambda c: 1.0 / counts[c]).to_numpy()
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_w, dtype=torch.double),
        num_samples=len(train_df),
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, max_batches: int | None = None):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for i, (x, y, _) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    return total_loss / max(seen, 1), correct / max(seen, 1)


def train_one_epoch(model, loader, criterion, optimizer, device, max_batches: int | None = None):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for i, (x, y, _) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    return total_loss / max(seen, 1), correct / max(seen, 1)


def save_ckpt(path: Path, model, arch: str, classes: list[str], val_acc: float, val_loss: float, epoch: int, phase: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": arch,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "classes": classes,
            "num_classes": len(classes),
            "img_size": IMG_SIZE,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "val_acc": float(val_acc),
            "val_loss": float(val_loss),
            "epoch": epoch,
            "phase": phase,
        },
        path,
    )


def train_arch(arch: str, args) -> dict:
    seed_everything(args.seed)
    device = get_device(args.device)
    cfg = copy.deepcopy(DEFAULT_CFG[arch])
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.smoke:
        cfg["head_epochs"] = 1
        cfg["ft_epochs"] = 0 if arch == "baseline_cnn" else 1

    import pandas as pd

    df = pd.read_csv(SPLIT_CSV)
    classes = sorted(df["label"].unique().tolist())
    num_classes = len(classes)
    train_loader, val_loader = make_loaders(df, cfg["batch_size"], args.num_workers, smoke=args.smoke)
    print(f"[{arch}] device={device} train={len(train_loader.sampler)} val={len(val_loader.dataset)} "
          f"classes={num_classes} smoke={args.smoke}", flush=True)

    model = build_model(arch, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    history: list[dict] = []
    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0, "phase": ""}
    max_batches = 6 if args.smoke else None
    t_start = time.time()

    def run_phase(phase: str, epochs: int, optimizer, scheduler, patience: int):
        nonlocal best
        bad = 0
        for ep in range(1, epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, max_batches)
            va_loss, va_acc = evaluate_loader(model, val_loader, criterion, device, max_batches)
            lr_now = optimizer.param_groups[-1]["lr"]
            if scheduler is not None:
                scheduler.step()
            elapsed = time.time() - t0
            rec = {
                "phase": phase,
                "epoch": ep,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "lr": lr_now,
                "seconds": elapsed,
            }
            history.append(rec)
            print(f"[{arch}] {phase} {ep}/{epochs} tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} "
                  f"va_loss={va_loss:.4f} va_acc={va_acc:.4f} lr={lr_now:.2e} ({elapsed:.1f}s)", flush=True)
            improved = (va_acc > best["val_acc"]) or (va_acc == best["val_acc"] and va_loss < best["val_loss"])
            if improved:
                best = {"val_acc": va_acc, "val_loss": va_loss, "epoch": ep, "phase": phase}
                save_ckpt(CKPT_DIR / f"{arch}_best.pt", model, arch, classes, va_acc, va_loss, len(history), f"{phase}:{ep}")
                bad = 0
            else:
                bad += 1
                if bad >= patience and not args.smoke:
                    print(f"[{arch}] early stopping in {phase} (no val improvement for {patience} epochs)", flush=True)
                    break

    if arch == "baseline_cnn":
        set_backbone_trainable(arch, model, True)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["head_lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["head_epochs"])
        run_phase("train", cfg["head_epochs"], opt, sched, cfg["patience"])
    else:
        # Phase 1: frozen backbone, train the new head
        set_backbone_trainable(arch, model, False)
        head_params = [p for p in head_parameters(arch, model)]
        opt = torch.optim.AdamW(head_params, lr=cfg["head_lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["head_epochs"], 1))
        run_phase("head", cfg["head_epochs"], opt, sched, cfg["patience"])
        # Phase 2: unfreeze everything and fine-tune with a smaller LR
        set_backbone_trainable(arch, model, True)
        opt = torch.optim.AdamW(
            [
                {"params": backbone_parameters(arch, model), "lr": cfg["ft_lr"]},
                {"params": head_parameters(arch, model), "lr": cfg["ft_head_lr"]},
            ],
            weight_decay=cfg["weight_decay"],
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["ft_epochs"], 1))
        run_phase("finetune", cfg["ft_epochs"], opt, sched, cfg["patience"])

    save_ckpt(CKPT_DIR / f"{arch}_last.pt", model, arch, classes, history[-1]["val_acc"], history[-1]["val_loss"],
              len(history), "last")
    elapsed = time.time() - t_start
    summary = {
        "arch": arch,
        "params_trainable": count_params(model),
        "smoke": bool(args.smoke),
        "device": str(device),
        "best": best,
        "total_seconds": elapsed,
        "config": cfg,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METRICS_DIR / f"history_{arch}{'_smoke' if args.smoke else ''}.json"
    out_path.write_text(json.dumps({"summary": summary, "history": history}, indent=2))
    print(f"[{arch}] best val_acc={best['val_acc']:.4f} (phase {best['phase']}) in {elapsed:.1f}s -> {out_path}", flush=True)
    return summary


def finalize_best() -> None:
    """Compare *_best.pt checkpoints by val accuracy and publish the winner."""
    candidates = []
    for p in sorted(CKPT_DIR.glob("*_best.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        candidates.append((ck["val_acc"], -ck["val_loss"], p, ck))
    if not candidates:
        raise SystemExit("No checkpoints found. Train a model first.")
    candidates.sort(reverse=True, key=lambda t: (t[0], t[1]))
    val_acc, _, src, ck = candidates[0]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, BEST_MODEL_PATH)
    info = {
        "arch": ck["arch"],
        "source_checkpoint": src.name,
        "val_acc": ck["val_acc"],
        "val_loss": ck["val_loss"],
        "num_classes": ck["num_classes"],
        "classes": ck["classes"],
        "img_size": ck["img_size"],
        "mean": ck["mean"],
        "std": ck["std"],
        "params": count_params_from_ckpt(ck),
        "model_file_mb": round(BEST_MODEL_PATH.stat().st_size / 1e6, 2),
    }
    MODEL_INFO_PATH.write_text(json.dumps(info, indent=2))
    print("Published best model:", ck["arch"], f"val_acc={ck['val_acc']:.4f}", "->", BEST_MODEL_PATH)
    for va, _, p, c in candidates:
        print(f"  candidate {p.name}: val_acc={c['val_acc']:.4f}")


def count_params_from_ckpt(ck) -> int:
    return int(sum(v.numel() for v in ck["state_dict"].values() if v.dtype.is_floating_point))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCHS), default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1-2 epochs")
    ap.add_argument("--finalize", action="store_true", help="publish best checkpoint to models/")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.finalize and not args.arch:
        finalize_best()
    else:
        if not args.arch:
            raise SystemExit("Pass --arch {baseline_cnn,efficientnet_b0,resnet50} or --finalize")
        train_arch(args.arch, args)
        if not args.smoke:
            finalize_best()
