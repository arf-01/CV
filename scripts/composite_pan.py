"""Generate filtered foreground-segmented pan composites for train_ds only."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from rembg import new_session, remove
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parent.parent
CLASSES = ("food_organics", "metal", "paper", "plastic")


def filter_and_clean_alpha(
    alpha: np.ndarray,
    min_fg: float = 0.035,
    max_fg: float = 0.80,
    max_border: float = 0.40,
    min_confidence: float = 0.72,
) -> tuple[bool, np.ndarray, str]:
    """Filter unreliable segmentation masks and drop isolated background specks."""
    mask = alpha > 128
    fg_raw = float(mask.mean())
    if fg_raw < min_fg:
        return False, alpha, "too_small"
    if fg_raw > max_fg:
        return False, alpha, "too_large"

    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if float(border.mean()) > max_border:
        return False, alpha, "border_overflow"

    if float(alpha[mask].mean()) / 255.0 < min_confidence:
        return False, alpha, "low_alpha_conf"

    labeled, n_cc = ndimage.label(mask)
    if n_cc == 0:
        return False, alpha, "empty_cc"
    areas = np.bincount(labeled.ravel())[1:]
    max_area = int(areas.max())
    keep_ids = np.where(areas >= max(25, 0.05 * max_area))[0] + 1
    clean_mask = np.isin(labeled, keep_ids)
    if float(clean_mask.mean()) < min_fg:
        return False, alpha, "fragmented"

    cleaned_alpha = np.where(clean_mask, alpha, 0).astype(np.uint8)
    return True, cleaned_alpha, "ok"


def composite_onto_pan(
    fg_rgb: np.ndarray,
    alpha_u8: np.ndarray,
    pan_im: Image.Image,
    rng: random.Random,
    canvas_size: int = 524,
) -> Image.Image:
    """Place a segmented object onto a jittered empty-pan crop with a soft cast shadow."""
    ys, xs = np.where(alpha_u8 > 64)
    y0, y1 = max(0, int(ys.min()) - 4), min(fg_rgb.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(fg_rgb.shape[1], int(xs.max()) + 5)

    obj_rgb = Image.fromarray(fg_rgb[y0:y1, x0:x1], mode="RGB")
    obj_alpha = Image.fromarray(alpha_u8[y0:y1, x0:x1], mode="L")

    # Randomize pan background orientation and subtle brightness/contrast to avoid fixed-pixel leakage.
    bg = pan_im.copy()
    rot_k = rng.choice((0, 90, 180, 270))
    if rot_k:
        bg = bg.rotate(rot_k)
    if rng.random() < 0.5:
        bg = bg.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        bg = bg.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    bg = ImageEnhance.Brightness(bg).enhance(rng.uniform(0.92, 1.08))
    bg = ImageEnhance.Contrast(bg).enhance(rng.uniform(0.94, 1.06))
    bg_arr = np.asarray(bg.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR), dtype=np.float32)

    # Scale object to occupy a realistic pan footprint (45%-82% of canvas side).
    target_max = int(canvas_size * rng.uniform(0.45, 0.82))
    scale = min(target_max / max(obj_rgb.width, 1), target_max / max(obj_rgb.height, 1))
    new_w = max(16, int(round(obj_rgb.width * scale)))
    new_h = max(16, int(round(obj_rgb.height * scale)))
    obj_rgb = obj_rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
    obj_alpha = obj_alpha.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # Mild object exposure jitter toward ambient pan lighting.
    obj_rgb = ImageEnhance.Brightness(obj_rgb).enhance(rng.uniform(0.93, 1.07))

    pad_x = max(0, canvas_size - new_w)
    pad_y = max(0, canvas_size - new_h)
    ox = rng.randint(0, pad_x)
    oy = rng.randint(0, pad_y)

    full_rgb = np.zeros((canvas_size, canvas_size, 3), dtype=np.float32)
    full_alpha = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    full_rgb[oy : oy + new_h, ox : ox + new_w] = np.asarray(obj_rgb, dtype=np.float32)
    raw_a = np.asarray(obj_alpha, dtype=np.float32) / 255.0

    # Soften 1-2px matte seam while keeping interior opaque.
    soft_a = ndimage.gaussian_filter(raw_a, sigma=0.9)
    full_alpha[oy : oy + new_h, ox : ox + new_w] = np.minimum(raw_a, soft_a)

    # Cast soft top-left-lit shadow onto the pan before pasting object.
    dx = rng.randint(10, 24)
    dy = rng.randint(6, 18)
    shadow_src = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    sx0, sy0 = min(canvas_size, ox + dx), min(canvas_size, oy + dy)
    sw, sh = max(0, min(new_w, canvas_size - sx0)), max(0, min(new_h, canvas_size - sy0))
    if sw > 0 and sh > 0:
        shadow_src[sy0 : sy0 + sh, sx0 : sx0 + sw] = raw_a[:sh, :sw]
    shadow_alpha = ndimage.gaussian_filter(shadow_src, sigma=rng.uniform(10.0, 15.0))
    shadow_strength = rng.uniform(0.22, 0.34)
    lit_bg = bg_arr * (1.0 - shadow_strength * shadow_alpha[..., None])

    comp = lit_bg * (1.0 - full_alpha[..., None]) + full_rgb * full_alpha[..., None]
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")


OOD_NON_GLASS_SUBDIRS = ("Cardboard", "Textile Trash", "Miscellaneous Trash", "Vegetation")


def _composite_file_list(
    src_files: list[Path],
    out_dir: Path,
    prefix: str,
    pan_im: Image.Image,
    session,
    rng: random.Random,
    max_keep: int,
    preview_list: list[tuple[str, Image.Image]] | None = None,
    preview_label: str = "",
) -> dict:
    """Segment and composite up to max_keep source images into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = 0
    rejected: dict[str, int] = {}
    for src_path in src_files:
        if kept >= max_keep:
            break
        with Image.open(src_path) as im:
            rgb_im = im.convert("RGB")
            rgb_arr = np.asarray(rgb_im, dtype=np.uint8)
            cut_rgba = remove(rgb_im, session=session)
            alpha_u8 = np.asarray(cut_rgba.split()[-1], dtype=np.uint8)

        ok, clean_alpha, reason = filter_and_clean_alpha(alpha_u8)
        if not ok:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue

        comp_im = composite_onto_pan(rgb_arr, clean_alpha, pan_im, rng)
        out_path = out_dir / f"{prefix}{src_path.stem}.jpg"
        comp_im.save(out_path, quality=92)
        kept += 1
        if preview_list is not None and len([c for c, _ in preview_list if c == preview_label]) < 4:
            preview_list.append((preview_label, comp_im))

    return {"candidates_checked": kept + sum(rejected.values()), "kept": kept, "rejected": rejected}


def generate_pan_composites(
    dataset_dir: Path,
    empty_pan_path: Path,
    max_per_class: int = 240,
    seed: int = 42,
    overwrite: bool = True,
    preview_path: Path | None = None,
) -> dict:
    """Create filtered pan-composited copies of RealWaste train_ds images across all 4 classes."""
    if not empty_pan_path.is_file():
        raise FileNotFoundError(f"Empty pan image missing: {empty_pan_path}")

    rng = random.Random(seed)
    pan_im = Image.open(empty_pan_path).convert("RGB")
    session = new_session("u2net")

    train_root = dataset_dir / "train_ds"
    summary: dict[str, dict] = {}
    previews: list[tuple[str, Image.Image]] = []

    for cls in CLASSES:
        cls_dir = train_root / cls
        if overwrite:
            for old in cls_dir.glob("panrw_*.jpg"):
                old.unlink()

        rw_files = sorted(cls_dir.glob("rw_*.jpg"))
        rng.shuffle(rw_files)
        summary[cls] = _composite_file_list(
            rw_files, cls_dir, "panrw_", pan_im, session, rng, max_per_class, previews, cls
        )

    if preview_path is not None and previews:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        tile = 200
        canvas = Image.new("RGB", (4 * tile, len(CLASSES) * tile), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        by_cls = {c: [im for cc, im in previews if cc == c] for c in CLASSES}
        for r, cls in enumerate(CLASSES):
            for c_idx, im in enumerate(by_cls[cls][:4]):
                canvas.paste(im.resize((tile, tile)), (c_idx * tile, r * tile))
                draw.rectangle([c_idx * tile, r * tile, c_idx * tile + 120, r * tile + 18], fill=(0, 0, 0))
                draw.text((c_idx * tile + 4, r * tile + 3), f"panrw_{cls[:6]}", fill=(255, 255, 0))
        canvas.save(preview_path, quality=90)

    out_stats = dataset_dir / "composite_stats.json"
    out_stats.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def generate_pan_ood_composites(
    out_dir: Path,
    empty_pan_path: Path,
    realwaste_dir: Path,
    max_per_folder: int = 100,
    seed: int = 42,
) -> dict:
    """Create non-glass PanOOD composites on the empty pan for Outlier Exposure training."""
    if not empty_pan_path.is_file():
        raise FileNotFoundError(f"Empty pan image missing: {empty_pan_path}")

    rng = random.Random(seed)
    pan_im = Image.open(empty_pan_path).convert("RGB")
    session = new_session("u2net")
    panood_dir = out_dir / "panood"
    panood_dir.mkdir(parents=True, exist_ok=True)
    for old in panood_dir.glob("panood_*.jpg"):
        old.unlink()

    summary: dict[str, dict] = {}
    for folder_name in OOD_NON_GLASS_SUBDIRS:
        if "glass" in folder_name.lower():
            raise ValueError(f"Glass folder forbidden in OOD pool: {folder_name}")
        src_dir = realwaste_dir / folder_name
        if not src_dir.is_dir():
            continue
        files = sorted(
            p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        rng.shuffle(files)
        tok = folder_name.lower().replace(" ", "_")
        summary[folder_name] = _composite_file_list(
            files, panood_dir, f"panood_{tok}_", pan_im, session, rng, max_per_folder
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ood_composite_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate filtered pan composites on train_ds or PanOOD.")
    parser.add_argument("--mode", choices=("id", "ood"), default="id")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "waste_4class_split")
    parser.add_argument("--realwaste", type=Path, default=REPO_ROOT / "data" / "RealWaste")
    parser.add_argument("--ood-out", type=Path, default=REPO_ROOT / "data" / "ood_non_glass")
    parser.add_argument("--empty-pan", type=Path, default=REPO_ROOT / "hardware" / "empty_pan_ref.jpg")
    parser.add_argument("--max-per-class", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "ood":
        res = generate_pan_ood_composites(
            args.ood_out,
            args.empty_pan,
            args.realwaste,
            max_per_folder=args.max_per_class,
            seed=args.seed,
        )
    else:
        res = generate_pan_composites(
            args.dataset,
            args.empty_pan,
            max_per_class=args.max_per_class,
            seed=args.seed,
            overwrite=True,
            preview_path=args.preview,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
