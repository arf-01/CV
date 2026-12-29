"""Post-hoc Energy & Uncertainty OOD calibration and scoring utilities for WasteX."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_ID_CLASSES = ("food_organics", "metal", "paper", "plastic")
DEFAULT_OOD_SUBDIRS = ("Glass", "Cardboard", "Textile Trash", "Miscellaneous Trash", "Vegetation")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_energy_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute free energy E(x; T) = -T * logsumexp(z / T); higher means more OOD-like."""
    t = max(float(temperature), 1e-4)
    return (-t * logsumexp(logits / t, axis=-1)).astype(np.float64)


def evaluate_ood_and_uncertainty(
    logits: np.ndarray,
    probs: np.ndarray,
    ood_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply post-hoc Energy OOD and MSP/Margin uncertainty gates on a single sample."""
    order = np.argsort(-probs)
    top1_prob = float(probs[int(order[0])])
    margin = float(probs[int(order[0])] - probs[int(order[1])]) if len(probs) > 1 else top1_prob

    cfg = ood_cfg or {}
    temperature = float(cfg.get("temperature", 1.0))
    energy = float(compute_energy_from_logits(logits.reshape(1, -1), temperature=temperature)[0])
    enabled = bool(cfg.get("enabled", False))

    if not enabled:
        return {
            "enabled": False,
            "is_ood": False,
            "is_uncertain": False,
            "ood_score": round(energy, 4),
            "reason": "ood_disabled",
        }

    e_thresh = cfg.get("energy_threshold")
    min_conf = float(cfg.get("min_confidence", 0.55))
    min_margin = float(cfg.get("min_margin", 0.15))

    is_ood = e_thresh is not None and energy > float(e_thresh)
    is_uncertain = (not is_ood) and (top1_prob < min_conf or margin < min_margin)
    reason = "energy_ood" if is_ood else ("low_conf_or_margin" if is_uncertain else "confident_id")
    return {
        "enabled": True,
        "is_ood": bool(is_ood),
        "is_uncertain": bool(is_uncertain),
        "ood_score": round(energy, 4),
        "reason": reason,
    }


class _ImageFolderFlatDataset(Dataset):
    """Load all image files from selected folders for OOD evaluation."""

    def __init__(self, paths: list[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            return self.transform(im.convert("RGB")), self.paths[idx].name


def _collect_ood_paths(realwaste_dir: Path, ood_subdirs: tuple[str, ...]) -> list[Path]:
    paths: list[Path] = []
    if not realwaste_dir.is_dir():
        return paths
    for sub in ood_subdirs:
        folder = realwaste_dir / sub
        if not folder.is_dir():
            continue
        paths.extend(
            p for p in sorted(folder.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    return paths


def _collect_logits(pt2_mod, loader: DataLoader) -> tuple[np.ndarray, np.ndarray | None]:
    logits_list, targets_list = [], []
    has_int_labels = False
    with torch.inference_mode():
        for imgs, targets in loader:
            logits_list.append(pt2_mod(imgs).cpu().numpy())
            if isinstance(targets, torch.Tensor):
                has_int_labels = True
                targets_list.append(targets.cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(targets_list, axis=0) if has_int_labels else None
    return logits, labels


def _pipan_mask(dataset: datasets.ImageFolder) -> np.ndarray:
    return np.array([Path(p).name.startswith("pi_") for p, _ in dataset.samples], dtype=bool)


def run_ood_calibration(
    pt2_path: Path,
    cfg_path: Path,
    val_dir: Path,
    realwaste_dir: Path,
    tpr_target: float = 0.97,
    temperature: float = 1.0,
    min_confidence: float = 0.60,
    min_margin: float = 0.25,
    action: str = "hold_and_notify",
    apply_to_config: bool = False,
    calibration_json_path: Path | None = None,
) -> dict[str, Any]:
    """Calibrate Energy + Confidence/Margin thresholds on val_ds ID data and check PiPan & OOD."""
    if not pt2_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(f"Missing model or config: {pt2_path}, {cfg_path}")

    inf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    norm = inf_cfg.get("normalization") or {}
    mean = norm.get("mean", [0.485, 0.456, 0.406])
    std = norm.get("std", [0.229, 0.224, 0.225])
    sz = int((inf_cfg.get("input_size") or [224, 224])[0])

    eval_transform = transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    pt2_mod = torch.export.load(str(pt2_path)).module()
    val_ds = datasets.ImageFolder(root=val_dir, transform=eval_transform)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    id_logits, id_labels = _collect_logits(pt2_mod, val_loader)
    id_preds = id_logits.argmax(axis=1)
    correct_mask = id_preds == id_labels
    id_energies = compute_energy_from_logits(id_logits, temperature=temperature)
    correct_energies = id_energies[correct_mask] if correct_mask.any() else id_energies

    energy_thresh = float(np.quantile(correct_energies, float(tpr_target)))
    id_exps = np.exp(id_logits - id_logits.max(axis=1, keepdims=True))
    id_probs = id_exps / id_exps.sum(axis=1, keepdims=True)
    id_sorted_probs = np.sort(id_probs, axis=1)
    id_confs = id_sorted_probs[:, -1]
    id_margins = id_confs - id_sorted_probs[:, -2]

    pipan_val_m = _pipan_mask(val_ds)
    report: dict[str, Any] = {
        "model_path": str(pt2_path),
        "model_sha256": _file_sha256(pt2_path),
        "temperature": temperature,
        "tpr_target": tpr_target,
        "id_val_count": len(id_logits),
        "id_val_correct": int(correct_mask.sum()),
        "id_energy_quantiles": {
            "p50": round(float(np.quantile(correct_energies, 0.50)), 4),
            "p90": round(float(np.quantile(correct_energies, 0.90)), 4),
            "p95": round(float(np.quantile(correct_energies, 0.95)), 4),
            "p97": round(float(np.quantile(correct_energies, 0.97)), 4),
            "p98": round(float(np.quantile(correct_energies, 0.98)), 4),
            "p99": round(float(np.quantile(correct_energies, 0.99)), 4),
        },
        "recommended_energy_threshold": round(energy_thresh, 4),
        "id_flagged_rate_at_thresh": round(float((id_energies > energy_thresh).mean()), 4),
        "id_uncertain_rate": round(float(((id_energies <= energy_thresh) & ((id_confs < min_confidence) | (id_margins < min_margin))).mean()), 4),
    }

    if pipan_val_m.any():
        pv_e, pv_c, pv_m = id_energies[pipan_val_m], id_confs[pipan_val_m], id_margins[pipan_val_m]
        report["pipan_val_check"] = {
            "count": int(pipan_val_m.sum()),
            "false_ood_rate": round(float((pv_e > energy_thresh).mean()), 4),
            "uncertain_rate": round(float(((pv_e <= energy_thresh) & ((pv_c < min_confidence) | (pv_m < min_margin))).mean()), 4),
            "max_energy": round(float(pv_e.max()), 4),
        }

    test_dir = val_dir.parent / "test_ds"
    if test_dir.is_dir():
        test_ds = datasets.ImageFolder(root=test_dir, transform=eval_transform)
        pt_m = _pipan_mask(test_ds)
        if pt_m.any():
            pi_test_paths = [Path(p) for (p, _), keep in zip(test_ds.samples, pt_m) if keep]
            pt_ds = _ImageFolderFlatDataset(pi_test_paths, eval_transform)
            pt_logits, _ = _collect_logits(pt2_mod, DataLoader(pt_ds, batch_size=32, shuffle=False, num_workers=0))
            pt_e = compute_energy_from_logits(pt_logits, temperature=temperature)
            pt_exps = np.exp(pt_logits - pt_logits.max(axis=1, keepdims=True))
            pt_probs = pt_exps / pt_exps.sum(axis=1, keepdims=True)
            pt_sp = np.sort(pt_probs, axis=1)
            pt_c, pt_mg = pt_sp[:, -1], pt_sp[:, -1] - pt_sp[:, -2]
            report["pipan_test_check"] = {
                "count": len(pt_e),
                "false_ood_rate": round(float((pt_e > energy_thresh).mean()), 4),
                "uncertain_rate": round(float(((pt_e <= energy_thresh) & ((pt_c < min_confidence) | (pt_mg < min_margin))).mean()), 4),
                "max_energy": round(float(pt_e.max()), 4),
            }

    ood_paths = _collect_ood_paths(realwaste_dir, DEFAULT_OOD_SUBDIRS)
    if ood_paths:
        ood_ds = _ImageFolderFlatDataset(ood_paths, eval_transform)
        ood_loader = DataLoader(ood_ds, batch_size=32, shuffle=False, num_workers=0)
        ood_logits, _ = _collect_logits(pt2_mod, ood_loader)
        ood_energies = compute_energy_from_logits(ood_logits, temperature=temperature)
        ood_exps = np.exp(ood_logits - ood_logits.max(axis=1, keepdims=True))
        ood_probs = ood_exps / ood_exps.sum(axis=1, keepdims=True)
        ood_sp = np.sort(ood_probs, axis=1)
        ood_confs = ood_sp[:, -1]
        ood_margins = ood_confs - ood_sp[:, -2]

        # Positive class (1) = OOD (higher energy), Negative class (0) = ID
        y_bin = np.concatenate([np.zeros(len(id_energies)), np.ones(len(ood_energies))])
        scores = np.concatenate([id_energies, ood_energies])
        auroc = float(roc_auc_score(y_bin, scores))
        fpr, tpr, _ = roc_curve(y_bin, scores)
        # FPR when 95% of OOD is caught, plus OOD recall at calibrated Energy & Margin thresholds
        idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
        fpr95 = float(fpr[min(idx95, len(fpr) - 1)])

        report["ood_eval"] = {
            "ood_count": len(ood_energies),
            "ood_energy_mean": round(float(ood_energies.mean()), 4),
            "ood_energy_p10": round(float(np.quantile(ood_energies, 0.10)), 4),
            "ood_energy_p50": round(float(np.quantile(ood_energies, 0.50)), 4),
            "auroc_energy": round(auroc, 4),
            "fpr_at_95_ood_tpr": round(fpr95, 4),
            "ood_caught_by_energy": round(float((ood_energies > energy_thresh).mean()), 4),
            "ood_flagged_by_energy_or_margin": round(
                float(((ood_energies > energy_thresh) | (ood_confs < min_confidence) | (ood_margins < min_margin)).mean()),
                4,
            ),
        }

    ood_block = {
        "enabled": bool(apply_to_config),
        "mode": "energy+margin",
        "tpr_target": float(tpr_target),
        "temperature": float(temperature),
        "energy_threshold": round(energy_thresh, 4),
        "min_confidence": float(min_confidence),
        "min_margin": float(min_margin),
        "action": action,
        "uncertain_action": "hold_and_notify",
        "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_sha256": report["model_sha256"],
    }
    report["ood_config"] = ood_block

    if apply_to_config:
        inf_cfg["ood_enabled"] = True
        inf_cfg["ood"] = ood_block
        cfg_path.write_text(json.dumps(inf_cfg, indent=2), encoding="utf-8")
        if calibration_json_path is not None and calibration_json_path.is_file():
            hw_cfg = json.loads(calibration_json_path.read_text(encoding="utf-8"))
            hw_cfg.setdefault("model", {})["ood"] = {
                "enabled": True,
                "mode": ood_block["mode"],
                "tpr_target": ood_block["tpr_target"],
                "temperature": ood_block["temperature"],
                "energy_threshold": ood_block["energy_threshold"],
                "min_confidence": ood_block["min_confidence"],
                "min_margin": ood_block["min_margin"],
                "action": ood_block["action"],
                "uncertain_action": ood_block["uncertain_action"],
            }
            calibration_json_path.write_text(json.dumps(hw_cfg, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate post-hoc Energy OOD thresholds for WasteX.")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "model.pt2")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "models" / "inference_config.json")
    parser.add_argument("--calibration-json", type=Path, default=REPO_ROOT / "hardware" / "calibration.json")
    parser.add_argument("--val-dir", type=Path, default=REPO_ROOT / "data" / "waste_4class_split" / "val_ds")
    parser.add_argument("--realwaste-dir", type=Path, default=REPO_ROOT / "data" / "RealWaste")
    parser.add_argument("--tpr-target", type=float, default=0.97)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--min-margin", type=float, default=0.25)
    parser.add_argument("--action", choices=("hold_and_notify", "sort_and_flag"), default="hold_and_notify")
    parser.add_argument("--apply", action="store_true", help="Write calibrated OOD thresholds into inference_config.json and calibration.json")
    args = parser.parse_args()

    res = run_ood_calibration(
        pt2_path=args.model,
        cfg_path=args.config,
        val_dir=args.val_dir,
        realwaste_dir=args.realwaste_dir,
        tpr_target=args.tpr_target,
        temperature=args.temperature,
        min_confidence=args.min_confidence,
        min_margin=args.min_margin,
        action=args.action,
        apply_to_config=args.apply,
        calibration_json_path=args.calibration_json,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
