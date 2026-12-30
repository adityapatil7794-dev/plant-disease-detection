"""Step 0 - inspect the dataset before any training.

Reports: folder structure, class count, images per class, corrupt files,
exact duplicates (md5) and near duplicates (dHash), image sizes and modes.
Writes data/dataset_audit.json and prints a human readable summary.
The original dataset files are only read, never modified.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import AUDIT_JSON, DATASET_DIR, DHASH_SIZE, IGNORE_DIRS  # noqa: E402

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dhash(img: Image.Image, hash_size: int = DHASH_SIZE) -> int:
    """Difference hash: 1 bit per comparison of neighbouring pixels."""
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    bits = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> None:
    if not DATASET_DIR.exists():
        raise SystemExit(f"Dataset directory not found: {DATASET_DIR}")

    top_dirs = sorted(p for p in DATASET_DIR.iterdir() if p.is_dir())
    class_dirs = [p for p in top_dirs if p.name not in IGNORE_DIRS]
    ignored = [p.name for p in top_dirs if p.name in IGNORE_DIRS]

    per_class: dict[str, int] = {}
    corrupt: list[str] = []
    md5_map: dict[str, list[str]] = defaultdict(list)
    hash_map: dict[str, int] = {}
    all_hashes: list[tuple[str, int]] = []
    sizes: Counter = Counter()
    modes: Counter = Counter()
    total = 0

    for cdir in class_dirs:
        files = sorted(
            f
            for f in cdir.iterdir()
            if f.is_file() and f.suffix.lower() in VALID_EXT
        )
        per_class[cdir.name] = len(files)
        for f in files:
            total += 1
            try:
                with Image.open(f) as im:
                    im.load()
                    sizes[f"{im.width}x{im.height}"] += 1
                    modes[im.mode] += 1
                    h = dhash(im)
                    md5 = hashlib.md5(f.read_bytes()).hexdigest()
            except Exception as exc:  # noqa: BLE001
                corrupt.append(f"{f.relative_to(DATASET_DIR)}: {exc}")
                continue
            md5_map[md5].append(str(f.relative_to(DATASET_DIR)))
            hash_map[str(f.relative_to(DATASET_DIR))] = h
            all_hashes.append((str(f.relative_to(DATASET_DIR)), h))

    exact_dupe_groups = [v for v in md5_map.values() if len(v) > 1]
    exact_dupes = sum(len(g) - 1 for g in exact_dupe_groups)

    # Near duplicates with a cheap banded LSH: two 256-bit hashes within a
    # small Hamming distance must agree exactly on at least one 64-bit band.
    bands = 4
    band_bits = (DHASH_SIZE * DHASH_SIZE) // bands
    band_mask = (1 << band_bits) - 1
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (_, h) in enumerate(all_hashes):
        for b in range(bands):
            key = (b, (h >> (b * band_bits)) & band_mask)
            buckets[key].append(idx)
    parent = list(range(len(all_hashes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    from src.config import DHASH_MAX_DISTANCE

    for idxs in buckets.values():
        if len(idxs) > 200:  # skip pathological buckets (e.g. all-black images)
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                if hamming(all_hashes[idxs[i]][1], all_hashes[idxs[j]][1]) <= DHASH_MAX_DISTANCE:
                    union(idxs[i], idxs[j])

    groups: dict[int, list[str]] = defaultdict(list)
    for idx, (path, _) in enumerate(all_hashes):
        groups[find(idx)].append(path)
    near_dupe_groups = [g for g in groups.values() if len(g) > 1]

    counts = sorted(per_class.values())
    audit = {
        "dataset_dir": str(DATASET_DIR),
        "ignored_folders": ignored,
        "num_classes": len(per_class),
        "total_images": total,
        "per_class": dict(sorted(per_class.items(), key=lambda kv: -kv[1])),
        "class_imbalance": {
            "min": counts[0] if counts else 0,
            "max": counts[-1] if counts else 0,
            "ratio_max_min": round(counts[-1] / max(counts[0], 1), 2) if counts else 0,
        },
        "corrupt_files": corrupt,
        "exact_duplicate_images": exact_dupes,
        "exact_duplicate_groups": len(exact_dupe_groups),
        "near_duplicate_groups": len(near_dupe_groups),
        "near_duplicate_images": sum(len(g) for g in near_dupe_groups),
        "near_duplicate_examples": near_dupe_groups[:5],
        "image_sizes_top": dict(sizes.most_common(8)),
        "image_modes": dict(modes),
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2))

    print(f"Dataset            : {DATASET_DIR}")
    print(f"Ignored folders    : {ignored}")
    print(f"Classes            : {len(per_class)}")
    print(f"Total images       : {total}")
    print(f"Corrupt files      : {len(corrupt)}")
    print(f"Exact duplicates   : {exact_dupes} images in {len(exact_dupe_groups)} groups")
    print(f"Near-duplicate grps: {len(near_dupe_groups)} ({audit['near_duplicate_images']} images)")
    print(f"Imbalance max/min  : {audit['class_imbalance']['ratio_max_min']}x")
    print(f"Image modes        : {dict(modes)}")
    print("\nImages per class:")
    for name, n in audit["per_class"].items():
        print(f"  {n:5d}  {name}")
    print("\nTop image sizes:", ", ".join(f"{k} ({v})" for k, v in sizes.most_common(5)))


if __name__ == "__main__":
    main()
