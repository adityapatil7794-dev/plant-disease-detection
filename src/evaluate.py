"""Step 3 - evaluate trained models on the held-out test split.

Produces (all under outputs/):
    metrics/test_metrics.json            headline metrics of the best model
    metrics/classification_report.csv/.txt
    metrics/confusion_matrix.csv (+ normalised) and figures/confusion_matrix.png
    metrics/per_class_metrics.csv
    metrics/model_comparison.csv + figures/model_comparison.png
    metrics/test_predictions.csv         every test image with prediction + confidence
    metrics/gradcam_examples.json
    metrics/latency.json                 CPU latency of every model
    figures/training_curves_<arch>.png, figures/val_accuracy_comparison.png
    figures/gradcam_correct.png, figures/gradcam_wrong.png
Also updates models/model_info.json with test metrics and latency.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    BEST_MODEL_PATH,
    DATASET_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_INFO_PATH,
    OUTPUTS_DIR,
    SPLIT_CSV,
)
from src.gradcam import overlay_heatmap
from src.predict import load_bundle, pil_to_tensor, predict_image  # noqa: E402
from src.preprocess import PlantDataset, build_transforms  # noqa: E402

CKPT_DIR = OUTPUTS_DIR / "checkpoints"
PLAIN_NAMES = {}  # filled from recommendations.json


def plain_name(cls: str) -> str:
    return PLAIN_NAMES.get(cls, cls.replace("_", " "))


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_loader(model, loader, device, classes: list[str]):
    model.eval()
    all_pred, all_true, all_conf, all_idx = [], [], [], []
    for x, y, _ in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        all_pred.append(pred.cpu().numpy())
        all_true.append(y.numpy())
        all_conf.append(conf.cpu().numpy())
        all_idx.append(torch.arange(len(y)))
    pred = np.concatenate(all_pred)
    true = np.concatenate(all_true)
    conf = np.concatenate(all_conf)
    idx = np.concatenate(all_idx)
    return pred, true, conf, idx


def metrics_from_preds(y_true, y_pred, classes):
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f1_w),
    }


def plot_training_curves(arch: str, history_path: Path, out_path: Path):
    data = json.loads(history_path.read_text())
    hist = data["history"]
    epochs = list(range(1, len(hist) + 1))
    phases = [h["phase"] for h in hist]
    tr_loss = [h["train_loss"] for h in hist]
    va_loss = [h["val_loss"] for h in hist]
    tr_acc = [h["train_acc"] for h in hist]
    va_acc = [h["val_acc"] for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(epochs, tr_loss, marker="o", label="train loss")
    axes[0].plot(epochs, va_loss, marker="o", label="val loss")
    axes[0].set_title(f"{arch}: loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, tr_acc, marker="o", label="train accuracy")
    axes[1].plot(epochs, va_acc, marker="o", label="val accuracy")
    axes[1].set_title(f"{arch}: accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # mark phase boundary (head -> finetune)
    if "head" in phases and "finetune" in phases:
        boundary = max(i for i, p in enumerate(phases) if p == "head") + 1.5
        for ax in axes:
            ax.axvline(boundary, color="grey", linestyle="--", alpha=0.7)
            ax.text(boundary + 0.1, ax.get_ylim()[1] * 0.97, "fine-tune", color="grey", fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def eval_latency_cpu(model_path: Path, test_df: pd.DataFrame, n: int = 40, n_cam: int = 8) -> dict:
    from src.gradcam import GradCAM

    model, info = load_bundle(model_path, device="cpu")
    model.eval()
    rng = np.random.default_rng(0)
    subset = test_df.sample(n=min(n, len(test_df)), random_state=0)
    imgs = [Image.open(DATASET_DIR / p).convert("RGB") for p in subset["path"]]
    # warm-up
    for im in imgs[:3]:
        _ = model(pil_to_tensor(im, info["img_size"], info["mean"], info["std"]))
    times = []
    with torch.no_grad():
        for im in imgs:
            t0 = time.perf_counter()
            x = pil_to_tensor(im, info["img_size"], info["mean"], info["std"])
            logits = model(x)
            _ = torch.softmax(logits, dim=1).argmax(dim=1)
            times.append((time.perf_counter() - t0) * 1000)

    cam_times = []
    cam = GradCAM(model, info["arch"])
    try:
        for im in imgs[:n_cam]:
            x = pil_to_tensor(im, info["img_size"], info["mean"], info["std"])
            t0 = time.perf_counter()
            cam(x)
            cam_times.append((time.perf_counter() - t0) * 1000)
    finally:
        cam.remove()

    stats = {
        "device": "cpu",
        "cpu": platform.processor() or platform.machine(),
        "machine": platform.machine(),
        "n_images": len(times),
        "end_to_end_ms": {
            "mean": float(np.mean(times)),
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
        },
        "gradcam_ms": {
            "mean": float(np.mean(cam_times)),
            "median": float(np.median(cam_times)),
            "n_images": len(cam_times),
        },
    }
    return stats


def gradcam_grid(examples: list[dict], out_path: Path, title: str):
    """Each example: {"path", "true", "pred", "confidence", "cam"}"""
    n = len(examples)
    if n == 0:
        return
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    if n == 1:
        axes = axes.reshape(2, 1)
    for j, ex in enumerate(examples):
        img = Image.open(DATASET_DIR / ex["path"]).convert("RGB")
        axes[0, j].imshow(img)
        axes[0, j].axis("off")
        axes[0, j].set_title(f"True: {ex['true']}\nPred: {ex['pred']} ({ex['confidence']*100:.1f}%)", fontsize=9)
        axes[1, j].imshow(ex["overlay"])
        axes[1, j].axis("off")
        axes[1, j].set_title("Grad-CAM", fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # plain-English display names
    rec_path = Path(__file__).resolve().parent.parent / "data" / "recommendations.json"
    if rec_path.exists():
        recs = json.loads(rec_path.read_text())
        for k, v in recs.items():
            if k.startswith("_"):
                continue
            PLAIN_NAMES[k] = v.get("display_name", k)

    df = pd.read_csv(SPLIT_CSV)
    classes = sorted(df["label"].unique().tolist())
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    device = get_device()
    print(f"Device: {device} | test images: {len(test_df)}")

    # ------------------------------------------------------------------
    # 1) Evaluate every trained checkpoint on the test set
    # ------------------------------------------------------------------
    comparison = []
    ckpts = sorted(CKPT_DIR.glob("*_best.pt"))
    if not ckpts:
        raise SystemExit("No checkpoints found - run train.py first.")

    for ckpt_path in ckpts:
        arch = ckpt_path.name.replace("_best.pt", "")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model, info = load_bundle(ckpt_path, device=device)
        loader = DataLoader(
            PlantDataset(test_df, build_transforms(train=False)),
            batch_size=64,
            shuffle=False,
            num_workers=4,
        )
        pred, true, conf, _ = predict_loader(model, loader, device, classes)
        m = metrics_from_preds(true, pred, classes)
        hist_path = METRICS_DIR / f"history_{arch}.json"
        train_min = None
        if hist_path.exists():
            train_min = round(json.loads(hist_path.read_text())["summary"]["total_seconds"] / 60, 2)
        lat = eval_latency_cpu(ckpt_path, test_df)
        (METRICS_DIR / f"latency_{arch}.json").write_text(json.dumps(lat, indent=2))
        n_params = sum(p.numel() for p in model.parameters())
        row = {
            "model": arch,
            "params_M": round(n_params / 1e6, 2),
            "model_size_MB": round(ckpt_path.stat().st_size / 1e6, 2),
            "val_acc": round(float(ck["val_acc"]), 4),
            "test_acc": round(m["accuracy"], 4),
            "test_precision_macro": round(m["precision_macro"], 4),
            "test_recall_macro": round(m["recall_macro"], 4),
            "test_f1_macro": round(m["f1_macro"], 4),
            "test_f1_weighted": round(m["f1_weighted"], 4),
            "train_time_min": train_min,
            "cpu_latency_ms": round(lat["end_to_end_ms"]["mean"], 1),
        }
        comparison.append(row)
        print(f"[{arch}] test_acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} "
              f"latency={row['cpu_latency_ms']} ms")
        del model

    comp_df = pd.DataFrame(comparison).sort_values("test_acc", ascending=False).reset_index(drop=True)
    comp_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    # comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(comp_df))
    w = 0.38
    ax.bar(x - w / 2, comp_df["test_acc"], w, label="test accuracy")
    ax.bar(x + w / 2, comp_df["test_f1_macro"], w, label="macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(comp_df["test_acc"]):
        ax.text(i - w / 2, v + 0.01, f"{v*100:.1f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2) Training curves + validation accuracy comparison
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for arch in comp_df["model"]:
        hp = METRICS_DIR / f"history_{arch}.json"
        if not hp.exists():
            continue
        hist = json.loads(hp.read_text())["history"]
        ax.plot(range(1, len(hist) + 1), [h["val_acc"] for h in hist], marker="o", markersize=3, label=arch)
        plot_training_curves(arch, hp, FIGURES_DIR / f"training_curves_{arch}.png")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Validation accuracy during training")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "val_accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3) Detailed report for the published best model
    # ------------------------------------------------------------------
    model, info = load_bundle(BEST_MODEL_PATH, device=device)
    loader = DataLoader(
        PlantDataset(test_df, build_transforms(train=False)),
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )
    pred, true, conf, _ = predict_loader(model, loader, device, classes)
    m = metrics_from_preds(true, pred, classes)

    # predictions dataframe (with original row index -> path)
    pred_df = pd.DataFrame(
        {
            "path": test_df["path"].values,
            "true_idx": true,
            "pred_idx": pred,
            "confidence": conf,
            "true": [classes[i] for i in true],
            "pred": [classes[i] for i in pred],
        }
    )
    pred_df["correct"] = pred_df["true_idx"] == pred_df["pred_idx"]
    pred_df.to_csv(METRICS_DIR / "test_predictions.csv", index=False)

    # classification report
    report_dict = classification_report(
        true, pred, target_names=classes, output_dict=True, zero_division=0
    )
    ct = pd.DataFrame(report_dict).transpose()
    ct.to_csv(METRICS_DIR / "classification_report.csv")
    (METRICS_DIR / "classification_report.txt").write_text(
        classification_report(true, pred, target_names=classes, digits=4, zero_division=0)
    )

    # per-class metrics
    p, r, f1, sup = precision_recall_fscore_support(true, pred, labels=list(range(len(classes))), zero_division=0)
    per_class = pd.DataFrame(
        {
            "class": classes,
            "display_name": [plain_name(c) for c in classes],
            "precision": np.round(p, 4),
            "recall": np.round(r, 4),
            "f1": np.round(f1, 4),
            "support": sup,
        }
    )
    per_class.to_csv(METRICS_DIR / "per_class_metrics.csv", index=False)

    # confusion matrices
    cm = confusion_matrix(true, pred, labels=list(range(len(classes))))
    cm_norm = confusion_matrix(true, pred, labels=list(range(len(classes))), normalize="true")
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(METRICS_DIR / "confusion_matrix.csv")
    pd.DataFrame(np.round(cm_norm, 4), index=classes, columns=classes).to_csv(
        METRICS_DIR / "confusion_matrix_normalized.csv"
    )
    short = [c.replace("Tomato__Tomato_", "Tomato_").replace("__", "_").replace("_", " ") for c in classes]
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=short, yticklabels=short,
                cbar_kws={"label": "test images"}, ax=ax, annot_kws={"size": 8})
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix - {info['arch']} on test set (n={len(test_df)})")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens", xticklabels=short, yticklabels=short,
                cbar_kws={"label": "row-normalised recall"}, ax=ax, annot_kws={"size": 7}, vmin=0, vmax=1)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Normalised confusion matrix - {info['arch']} (row = true class)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_normalized.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4) Grad-CAM examples: correct + wrong predictions
    # ------------------------------------------------------------------
    def collect(examples_df: pd.DataFrame, k: int):
        out = []
        for _, row in examples_df.head(k).iterrows():
            img = Image.open(DATASET_DIR / row["path"]).convert("RGB")
            res = predict_image(model, info, img, topk=3, with_gradcam=True)
            out.append(
                {
                    "path": row["path"],
                    "true": row["true"],
                    "pred": row["pred"],
                    "confidence": float(row["confidence"]),
                    "top3": res["topk"],
                    "overlay": res["overlay"],
                    "cam": res["cam"],
                }
            )
        return out

    rng = np.random.default_rng(42)
    correct_df = pred_df[pred_df["correct"]].sample(n=min(100, int(pred_df["correct"].sum())), random_state=42)
    wrong_df = pred_df[~pred_df["correct"]].sort_values("confidence", ascending=False)
    correct_examples = collect(correct_df, 4)
    wrong_examples = collect(wrong_df, 4)

    gradcam_grid(correct_examples, FIGURES_DIR / "gradcam_correct.png",
                 "Grad-CAM - correctly classified test images")
    gradcam_grid(wrong_examples, FIGURES_DIR / "gradcam_wrong.png",
                 "Grad-CAM - misclassified test images (highest confidence errors)")

    # save metadata (without big arrays)
    meta = {
        "correct": [{k: v for k, v in ex.items() if k not in ("overlay", "cam")} for ex in correct_examples],
        "wrong": [{k: v for k, v in ex.items() if k not in ("overlay", "cam")} for ex in wrong_examples],
    }
    (METRICS_DIR / "gradcam_examples.json").write_text(json.dumps(meta, indent=2))

    # also save a few single overlay PNGs for the app "examples" if desired
    examples_dir = OUTPUTS_DIR / "gradcam_examples"
    examples_dir.mkdir(exist_ok=True)
    for i, ex in enumerate(correct_examples + wrong_examples):
        Image.fromarray(ex["overlay"]).save(examples_dir / f"example_{i:02d}.png")

    # ------------------------------------------------------------------
    # 5) Headline metrics + update model_info.json
    # ------------------------------------------------------------------
    test_metrics = {
        "arch": info["arch"],
        "model_file_mb": round(BEST_MODEL_PATH.stat().st_size / 1e6, 2),
        "n_test": int(len(test_df)),
        **{k: round(v, 4) for k, v in m.items()},
        "top_confusions": top_confusions(cm, classes, k=5),
        "model_comparison": comp_df.to_dict("records"),
    }
    (METRICS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    # update model_info.json
    if MODEL_INFO_PATH.exists():
        minfo = json.loads(MODEL_INFO_PATH.read_text())
    else:
        minfo = {"arch": info["arch"], "classes": info["classes"]}
    minfo.update(
        {
            "test_acc": round(m["accuracy"], 4),
            "test_precision_macro": round(m["precision_macro"], 4),
            "test_recall_macro": round(m["recall_macro"], 4),
            "test_f1_macro": round(m["f1_macro"], 4),
            "test_f1_weighted": round(m["f1_weighted"], 4),
            "n_test": int(len(test_df)),
            "n_train": int((df["split"] == "train").sum()),
            "n_val": int((df["split"] == "val").sum()),
            "latency_cpu_ms": json.loads((METRICS_DIR / f"latency_{info['arch']}.json").read_text()),
            "model_comparison": comp_df.to_dict("records"),
            "per_class": per_class.to_dict("records"),
        }
    )
    MODEL_INFO_PATH.write_text(json.dumps(minfo, indent=2))

    print("\n=== Best model test metrics ===")
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"):
        print(f"  {k}: {m[k]:.4f}")
    print("Wrote metrics to", METRICS_DIR)


def top_confusions(cm: np.ndarray, classes: list[str], k: int = 5):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0]
    out = []
    for i, j in idx[:k]:
        if off[i, j] == 0:
            break
        out.append({"true": classes[int(i)], "pred": classes[int(j)], "count": int(off[i, j])})
    return out


if __name__ == "__main__":
    main()
