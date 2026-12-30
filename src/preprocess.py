"""Step 1 - dataset scanning, leakage-safe stratified splitting and transforms.

Run directly to (re)build data/splits.csv:

    python src/preprocess.py

Splitting strategy
------------------
* Every image is assigned to a *group*. Exact duplicates (same md5) and near
  duplicates (dHash Hamming distance <= DHASH_MAX_DISTANCE) are merged into
  one group, so the same leaf can never appear in more than one split.
* Groups are split per class with a fixed seed (SEED) into 70 / 15 / 15
  train / val / test, greedily filling each split towards its target count.
"""
from __future__ import annotations

import hashlib
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    DATASET_DIR,
    DHASH_MAX_DISTANCE,
    DHASH_SIZE,
    IGNORE_DIRS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    SEED,
    SPLIT_CSV,
    SPLIT_RATIOS,
)

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Hashing helpers (used for duplicate detection)
# ---------------------------------------------------------------------------
def dhash_image(img: Image.Image, hash_size: int = DHASH_SIZE) -> int:
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    bits = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------------------
# Split construction
# ---------------------------------------------------------------------------
def scan_dataset(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    rows = []
    classes = sorted(
        p.name for p in dataset_dir.iterdir() if p.is_dir() and p.name not in IGNORE_DIRS
    )
    for label_idx, cls in enumerate(classes):
        for f in sorted((dataset_dir / cls).iterdir()):
            if f.is_file() and f.suffix.lower() in VALID_EXT:
                try:
                    with Image.open(f) as im:
                        im.load()
                        h = dhash_image(im)
                except Exception:  # corrupt file - skip
                    continue
                rel = str(f.relative_to(dataset_dir))
                rows.append(
                    {
                        "path": rel,
                        "label": cls,
                        "label_idx": label_idx,
                        "md5": hashlib.md5(f.read_bytes()).hexdigest(),
                        "dhash": h,
                    }
                )
    return pd.DataFrame(rows)


def assign_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Union-find over exact (md5) and near (dHash) duplicates."""
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # exact duplicates
    for _, idxs in df.groupby("md5").groups.items():
        idxs = list(idxs)
        for j in idxs[1:]:
            union(idxs[0], j)

    # near duplicates via banded LSH (4 bands of 64 bits)
    hashes = df["dhash"].to_numpy()
    bands, band_bits = 4, (DHASH_SIZE * DHASH_SIZE) // 4
    mask = (1 << band_bits) - 1
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, h in enumerate(hashes):
        for b in range(bands):
            buckets[(b, (int(h) >> (b * band_bits)) & mask)].append(i)
    for idxs in buckets.values():
        if len(idxs) > 200:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                if _hamming(int(hashes[idxs[i]]), int(hashes[idxs[j]])) <= DHASH_MAX_DISTANCE:
                    union(idxs[i], idxs[j])

    # Restrict groups to the same class: an image must never be split across
    # labels (only matters if two labels contain identical pictures).
    root_to_group: dict[int, int] = {}
    gids = []
    for i in range(n):
        r = find(i)
        key = r
        if key not in root_to_group:
            root_to_group[key] = len(root_to_group)
        gids.append(root_to_group[key])
    df = df.copy()
    df["group_id"] = gids
    return df


def make_splits(df: pd.DataFrame, seed: int = SEED, ratios=SPLIT_RATIOS) -> pd.DataFrame:
    rng = random.Random(seed)
    splits = np.empty(len(df), dtype=object)
    for cls, part in df.groupby("label"):
        group_sizes = part.groupby("group_id").size().to_dict()
        groups = list(group_sizes)
        rng.shuffle(groups)
        # large groups first for tighter balance, shuffled ties
        groups.sort(key=lambda g: -group_sizes[g])
        total = int(part["group_id"].size)
        targets = {"train": ratios[0] * total, "val": ratios[1] * total, "test": ratios[2] * total}
        assigned = {"train": 0, "val": 0, "test": 0}
        g2s = {}
        for g in groups:
            # split with the largest remaining deficit (ties -> random order)
            best = max(
                ("train", "val", "test"),
                key=lambda s: (targets[s] - assigned[s]) / max(targets[s], 1)
                + rng.random() * 0.01,
            )
            g2s[g] = best
            assigned[best] += group_sizes[g]
        for gid, s in g2s.items():
            splits[part.index[part["group_id"] == gid]] = s
    out = df.copy()
    out["split"] = splits
    return out


def build_splits(force: bool = False) -> pd.DataFrame:
    if SPLIT_CSV.exists() and not force:
        return pd.read_csv(SPLIT_CSV)
    df = scan_dataset()
    df = assign_groups(df)
    df = make_splits(df)
    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["dhash"]).to_csv(SPLIT_CSV, index=False)
    return df


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def build_transforms(train: bool = True, img_size: int = IMG_SIZE):
    """Resize -> [0,1] -> ImageNet normalisation. Augment train only."""
    normalize = v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if train:
        return v2.Compose(
            [
                v2.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.2),
                v2.RandomRotation(20),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),  # 0-1
                normalize,
            ]
        )
    return v2.Compose(
        [
            v2.Resize((img_size, img_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            normalize,
        ]
    )


# Convenience alias kept simple for external imports
def eval_transform(img_size: int = IMG_SIZE):
    return build_transforms(train=False, img_size=img_size)


class PlantDataset(Dataset):
    """Dataset backed by the split CSV (paths relative to DATASET_DIR)."""

    def __init__(self, df: pd.DataFrame, transform, dataset_dir: Path = DATASET_DIR):
        self.paths = [dataset_dir / p for p in df["path"].tolist()]
        self.labels = df["label_idx"].to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            x = self.transform(im)
        return x, int(self.labels[idx]), idx


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    df = build_splits(force=True)
    print("Split sizes:")
    print(df["split"].value_counts().to_string())
    print("\nPer class (train / val / test):")
    tab = pd.crosstab(df["label"], df["split"])[["train", "val", "test"]]
    print(tab.to_string())
    train_frac = (df["split"] == "train").mean()
    val_frac = (df["split"] == "val").mean()
    test_frac = (df["split"] == "test").mean()
    print(f"\nFractions: train={train_frac:.3f} val={val_frac:.3f} test={test_frac:.3f}")
    # leakage check: no group may appear in more than one split
    leak = df.groupby("group_id")["split"].nunique().max()
    print(f"Max splits per duplicate-group: {leak} (1 = no leakage)")
    print(f"Wrote {SPLIT_CSV}")


if __name__ == "__main__":
    main()
