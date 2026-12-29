"""Build a unified, leakage-free 4-class dataset merging RealWaste, TrashNet, and Pi captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ("food_organics", "metal", "paper", "plastic")
SOURCES = {
    "rw": {
        "name": "RealWaste",
        "dir_names": {
            "food_organics": "Food Organics",
            "metal": "Metal",
            "paper": "Paper",
            "plastic": "Plastic",
        },
    },
    "tn": {
        "name": "TrashNet",
        "dir_names": {
            "metal": "metal",
            "paper": "paper",
            "plastic": "plastic",
        },
    },
    "pi": {
        "name": "PiPan",
        "dir_names": {
            "food_organics": "food_organics",
            "metal": "metal",
            "paper": "paper",
            "plastic": "plastic",
        },
    },
}
SPLITS = ("train_ds", "val_ds", "test_ds")
RATIOS = {"train_ds": 0.70, "val_ds": 0.20, "test_ds": 0.10}
NEAR_DUP_COSINE_THRESH = 0.97

# Known same-object sequence pinned to train_ds.
PIN_TO_TRAIN = {
    ("rw", "metal"): {"Metal_216.jpg", "Metal_217.jpg"},
}
# Cross-class mislabeled duplicates in TrashNet (excluded).
EXCLUDE_FILES = {
    ("tn", "metal"): {"metal91.jpg"},
    ("tn", "plastic"): {"plastic332.jpg"},
}

# Physical-item groups for Pi captures (prevents multi-angle leakage across splits).
PI_ITEM_GROUPS: dict[int, str] = {
    # food_organics (9 distinct items across 37 captures)
    26: "banana_peel_a", 27: "banana_peel_a", 28: "banana_peel_a", 29: "banana_peel_a", 30: "banana_peel_a",
    31: "white_bread", 32: "white_bread", 33: "white_bread", 34: "white_bread", 35: "white_bread", 57: "white_bread",
    36: "tea_bag", 37: "tea_bag", 38: "tea_bag", 39: "tea_bag",
    40: "orange_peel", 41: "orange_peel", 42: "orange_peel", 43: "orange_peel", 44: "orange_peel", 73: "orange_peel",
    45: "biscuits", 46: "biscuits", 47: "biscuits", 48: "biscuits",
    54: "banana_peel_b", 62: "banana_peel_b", 71: "banana_peel_b", 72: "banana_peel_b",
    55: "lemon_slices", 56: "lemon_slices",
    58: "brown_eggshell", 59: "brown_eggshell", 63: "brown_eggshell",
    86: "white_eggshell", 87: "white_eggshell", 88: "white_eggshell",
    # plastic (8 distinct items across 14 captures)
    11: "rc_bottle", 23: "rc_bottle",
    12: "clamshell",
    13: "fevicol_bottle", 75: "fevicol_bottle", 76: "fevicol_bottle", 77: "fevicol_bottle",
    15: "dew_bottle",
    60: "sensodyne_tube", 61: "sensodyne_tube",
    64: "shahi_wrapper",
    65: "sepnil_bottle", 66: "sepnil_bottle",
    78: "nivea_tube",
    # paper (5 distinct items across 11 captures)
    6: "crumpled_white", 25: "crumpled_white", 70: "crumpled_white",
    7: "printed_paper", 8: "printed_paper",
    14: "hp_usb_card", 79: "hp_usb_card",
    67: "dept_sheet", 68: "dept_sheet",
    82: "brown_craft", 83: "brown_craft",
    # metal (9 captures: 8 red can orientations + 1 foil)
    50: "crushed_foil",
}


def split_counts(total: int) -> dict[str, int]:
    """Compute exact integer 70/20/10 split sizes summing to total."""
    counts = {name: int(total * ratio) for name, ratio in RATIOS.items()}
    remaining = total - sum(counts.values())
    fractions = sorted(
        SPLITS,
        key=lambda name: total * RATIOS[name] - counts[name],
        reverse=True,
    )
    for name in fractions[:remaining]:
        counts[name] += 1
    return counts


def find_near_duplicates(files: list[Path], sim_thresh: float = NEAR_DUP_COSINE_THRESH) -> set[str]:
    """Return filenames belonging to zero-mean 64x64 near-duplicate pairs."""
    if len(files) < 2:
        return set()
    vecs = []
    for path in files:
        with Image.open(path) as im:
            im.load()
            arr = np.asarray(
                im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ).ravel()
            arr = arr - arr.mean()
            vecs.append(arr / (np.linalg.norm(arr) + 1e-8))
    mat = np.stack(vecs, axis=0)
    sim = mat @ mat.T
    hi_i, hi_j = np.where(np.triu(sim, k=1) > sim_thresh)
    pinned: set[str] = set()
    for i, j in zip(hi_i, hi_j):
        pinned.add(files[int(i)].name)
        pinned.add(files[int(j)].name)
    return pinned


def _extract_cap_id(path: Path) -> int | None:
    m = re.match(r"^cap_(\d+)_", path.name)
    return int(m.group(1)) if m else None


def split_pi_grouped(images: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    """Split Pi captures into train/val/test keeping physical objects grouped when >=3 groups exist."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in images:
        cid = _extract_cap_id(p)
        gname = PI_ITEM_GROUPS.get(cid, p.stem) if cid is not None else p.stem
        groups[gname].append(p)

    # If a class has fewer than 3 distinct physical objects (e.g. metal), ensure every split gets coverage.
    if len(groups) < 3:
        counts = split_counts(len(images))
        # Pin unique single-shot items (e.g. foil) to train_ds so rare textures stay in training.
        pinned = [p for g in groups.values() if len(g) == 1 for p in g]
        pool = [p for p in images if p not in pinned]
        rng.shuffle(pool)
        train_need = max(0, counts["train_ds"] - len(pinned))
        return {
            "train_ds": pinned + pool[:train_need],
            "val_ds": pool[train_need : train_need + counts["val_ds"]],
            "test_ds": pool[train_need + counts["val_ds"] :],
        }

    # Greedy group assignment matching target 70/20/10 image counts with >=1 group per split.
    group_list = list(groups.items())
    rng.shuffle(group_list)
    group_list.sort(key=lambda kv: len(kv[1]), reverse=True)

    targets = split_counts(len(images))
    buckets: dict[str, list[Path]] = {s: [] for s in SPLITS}
    # Seed smallest/unique groups into val/test first or ensure every bucket receives at least one group.
    for s in ("train_ds", "val_ds", "test_ds"):
        if group_list:
            _, items = group_list.pop() if s != "train_ds" else group_list.pop(0)
            buckets[s].extend(items)

    for _, items in group_list:
        best_split = min(
            SPLITS,
            key=lambda s: (len(buckets[s]) - targets[s]) / max(targets[s], 1),
        )
        buckets[best_split].extend(items)
    return buckets


def build_merged_4class_dataset(
    realwaste_dir: Path,
    trashnet_dir: Path,
    pi_dir: Path,
    dest_dir: Path,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """Create unified source-stratified 4-class dataset preserving original JPEGs."""
    for label, p in (("RealWaste", realwaste_dir), ("TrashNet", trashnet_dir), ("Pi captures", pi_dir)):
        if not p.is_dir():
            raise FileNotFoundError(f"{label} folder not found: {p}")

    if dest_dir.exists() and any(dest_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Destination not empty (pass --overwrite): {dest_dir}")
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    source_roots = {"rw": realwaste_dir, "tn": trashnet_dir, "pi": pi_dir}

    split_totals: dict[str, int] = {s: 0 for s in SPLITS}
    by_class_split: dict[str, dict[str, int]] = {c: {s: 0 for s in SPLITS} for c in CLASSES}
    by_source_class_split: dict[str, dict[str, dict[str, int]]] = {
        src: {c: {s: 0 for s in SPLITS} for c in CLASSES} for src in SOURCES
    }
    pinned_counts: dict[str, int] = {}
    sizes_by_source: dict[str, set[tuple[int, int]]] = defaultdict(set)
    rgb_sum = np.zeros(3, dtype=np.float64)
    rgb_sq_sum = np.zeros(3, dtype=np.float64)
    rgb_pixels = 0
    border_sums: dict[str, list[np.ndarray]] = defaultdict(list)
    md5_seen: set[str] = set()
    dup_md5 = 0

    for cls in CLASSES:
        for src_key, src_meta in SOURCES.items():
            dir_name = src_meta["dir_names"].get(cls)
            if not dir_name:
                continue
            src_folder = source_roots[src_key] / dir_name
            if not src_folder.is_dir():
                raise FileNotFoundError(f"Missing class folder: {src_folder}")

            excluded = EXCLUDE_FILES.get((src_key, cls), set())
            images = sorted(
                p for p in src_folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.name not in excluded
            )

            if src_key == "pi":
                split_items = split_pi_grouped(images, rng)
                pinned_counts[f"{src_key}/{cls}"] = 0
            else:
                auto_dups = find_near_duplicates(images)
                manual_pins = PIN_TO_TRAIN.get((src_key, cls), set())
                pinned_names = auto_dups | manual_pins
                pinned_items = [p for p in images if p.name in pinned_names]
                pool = [p for p in images if p.name not in pinned_names]
                rng.shuffle(pool)

                counts = split_counts(len(images))
                if len(pinned_items) > counts["train_ds"]:
                    raise RuntimeError(
                        f"Pinned near-duplicates ({len(pinned_items)}) exceed train split ({counts['train_ds']}) for {src_key}/{cls}"
                    )
                train_needed = counts["train_ds"] - len(pinned_items)
                split_items = {
                    "train_ds": pinned_items + pool[:train_needed],
                    "val_ds": pool[train_needed : train_needed + counts["val_ds"]],
                    "test_ds": pool[train_needed + counts["val_ds"] :],
                }
                pinned_counts[f"{src_key}/{cls}"] = len(pinned_items)

            for split in SPLITS:
                out_dir = dest_dir / split / cls
                out_dir.mkdir(parents=True, exist_ok=True)
                for img_path in split_items[split]:
                    out_name = f"{src_key}_{img_path.stem}.jpg"
                    out_path = out_dir / out_name
                    shutil.copy2(img_path, out_path)

                    md5 = hashlib.md5(out_path.read_bytes()).hexdigest()
                    if md5 in md5_seen:
                        dup_md5 += 1
                    md5_seen.add(md5)

                    with Image.open(out_path) as out_im:
                        out_rgb = out_im.convert("RGB")
                        sizes_by_source[src_key].add(out_rgb.size)
                        arr = np.asarray(out_rgb, dtype=np.float32) / 255.0
                        border = np.concatenate([
                            arr[:20].reshape(-1, 3),
                            arr[-20:].reshape(-1, 3),
                            arr[:, :20].reshape(-1, 3),
                            arr[:, -20:].reshape(-1, 3),
                        ], axis=0)
                        border_sums[src_key].append(border.mean(axis=0) * 255.0)
                        if split == "train_ds":
                            rgb_sum += arr.sum(axis=(0, 1))
                            rgb_sq_sum += (arr ** 2).sum(axis=(0, 1))
                            rgb_pixels += arr.shape[0] * arr.shape[1]

                n_items = len(split_items[split])
                split_totals[split] += n_items
                by_class_split[cls][split] += n_items
                by_source_class_split[src_key][cls][split] += n_items

    train_mean = (rgb_sum / rgb_pixels).tolist()
    train_std = np.sqrt(np.maximum(rgb_sq_sum / rgb_pixels - np.square(train_mean), 0.0)).tolist()

    train_class_totals = np.array([by_class_split[c]["train_ds"] for c in CLASSES], dtype=np.float64)
    class_weights = {
        c: round(float(train_class_totals.sum() / (len(CLASSES) * train_class_totals[i])), 4)
        for i, c in enumerate(CLASSES)
    }

    stats = {
        "classes": list(CLASSES),
        "sizes_by_source": {k: [list(s) for s in sorted(v)] for k, v in sizes_by_source.items()},
        "total_images": sum(split_totals.values()),
        "split_totals": split_totals,
        "by_class_split": {
            c: {**by_class_split[c], "total": sum(by_class_split[c].values())} for c in CLASSES
        },
        "by_source_class_split": by_source_class_split,
        "pinned_near_duplicates_to_train": pinned_counts,
        "exact_md5_duplicates_after_merge": dup_md5,
        "train_rgb_mean": [round(float(x), 4) for x in train_mean],
        "train_rgb_std": [round(float(x), 4) for x in train_std],
        "source_avg_border_rgb": {
            src: [round(float(v), 1) for v in np.mean(vals, axis=0)]
            for src, vals in border_sums.items()
        },
        "recommended_train_class_weights": class_weights,
        "seed": seed,
    }
    (dest_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified 4-class RealWaste + TrashNet + Pi dataset.")
    parser.add_argument("--realwaste", type=Path, default=REPO_ROOT / "data" / "RealWaste")
    parser.add_argument("--trashnet", type=Path, default=REPO_ROOT / "data" / "trashnet")
    parser.add_argument("--pi", type=Path, default=REPO_ROOT / "data" / "active_learning_labeled")
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "data" / "waste_4class_split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    stats = build_merged_4class_dataset(
        args.realwaste, args.trashnet, args.pi, args.dest, seed=args.seed, overwrite=args.overwrite
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
