"""Post-hoc Energy & Uncertainty OOD calibration and scoring utilities for WasteX."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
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
DEFAULT_TRASHNET_OOD_SUBDIRS = ("glass", "cardboard", "trash")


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


def _source_tag(path: str | Path) -> str:
    name = Path(path).name
    if name.startswith("pi_"):
        return "PiPan"
    if name.startswith("rw_"):
        return "RealWaste"
    if name.startswith("tn_"):
        return "TrashNet"
    if name.startswith("panrw_"):
        return "PanComp"
    return "Other"


def _compute_conf_and_margin(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exps / exps.sum(axis=1, keepdims=True)
    sorted_probs = np.sort(probs, axis=1)
    confs = sorted_probs[:, -1]
    margins = confs - sorted_probs[:, -2] if probs.shape[1] > 1 else confs
    return confs, margins


def _quantiles_dict(values: np.ndarray, specs: tuple[tuple[str, float], ...]) -> dict[str, float]:
    return {label: round(float(np.quantile(values, q)), 4) for label, q in specs}


def _evaluate_folder_ood(
    pt2_mod,
    folder_label: str,
    paths: list[Path],
    eval_transform,
    id_energies: np.ndarray,
    temperature: float,
    energy_thresh: float,
    min_confidence: float,
    min_margin: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    ds = _ImageFolderFlatDataset(paths, eval_transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    logits, _ = _collect_logits(pt2_mod, loader)
    energies = compute_energy_from_logits(logits, temperature=temperature)
    confs, margins = _compute_conf_and_margin(logits)
    y_bin = np.concatenate([np.zeros(len(id_energies)), np.ones(len(energies))])
    scores = np.concatenate([id_energies, energies])
    auroc = float(roc_auc_score(y_bin, scores))
    fpr, tpr, _ = roc_curve(y_bin, scores)
    idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])
    metrics = {
        "folder": folder_label,
        "count": int(len(energies)),
        "energy_mean": round(float(energies.mean()), 4),
        "energy_p10": round(float(np.quantile(energies, 0.10)), 4),
        "energy_p50": round(float(np.quantile(energies, 0.50)), 4),
        "conf_mean": round(float(confs.mean()), 4),
        "margin_mean": round(float(margins.mean()), 4),
        "auroc_energy": round(auroc, 4),
        "fpr_at_95_ood_tpr": round(fpr95, 4),
        "caught_by_energy": round(float((energies > energy_thresh).mean()), 4),
        "caught_by_energy_or_margin": round(
            float(((energies > energy_thresh) | (confs < min_confidence) | (margins < min_margin)).mean()),
            4,
        ),
    }
    return metrics, energies, confs, margins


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
    trashnet_dir: Path | None = None,
    return_arrays: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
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
    id_confs, id_margins = _compute_conf_and_margin(id_logits)
    correct_confs = id_confs[correct_mask] if correct_mask.any() else id_confs
    correct_margins = id_margins[correct_mask] if correct_mask.any() else id_margins

    pipan_val_m = _pipan_mask(val_ds)
    val_sources = np.array([_source_tag(p) for p, _ in val_ds.samples])
    id_val_by_source: dict[str, dict[str, Any]] = {}
    for src in ("RealWaste", "TrashNet", "PiPan"):
        m = val_sources == src
        if m.any():
            se, sc, sm = id_energies[m], id_confs[m], id_margins[m]
            id_val_by_source[src] = {
                "count": int(m.sum()),
                "acc": round(float(correct_mask[m].mean()), 4),
                "false_ood_rate": round(float((se > energy_thresh).mean()), 4),
                "uncertain_rate": round(float(((se <= energy_thresh) & ((sc < min_confidence) | (sm < min_margin))).mean()), 4),
                "energy_mean": round(float(se.mean()), 4),
                "max_energy": round(float(se.max()), 4),
                "conf_mean": round(float(sc.mean()), 4),
                "margin_mean": round(float(sm.mean()), 4),
            }

    report: dict[str, Any] = {
        "model_path": str(pt2_path),
        "model_sha256": _file_sha256(pt2_path),
        "temperature": temperature,
        "tpr_target": tpr_target,
        "id_val_count": len(id_logits),
        "id_val_correct": int(correct_mask.sum()),
        "id_energy_quantiles": _quantiles_dict(
            correct_energies,
            (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p97", 0.97), ("p98", 0.98), ("p99", 0.99)),
        ),
        "id_confidence_quantiles": _quantiles_dict(
            correct_confs,
            (("p1", 0.01), ("p2", 0.02), ("p5", 0.05), ("p10", 0.10), ("p25", 0.25), ("p50", 0.50)),
        ),
        "id_margin_quantiles": _quantiles_dict(
            correct_margins,
            (("p1", 0.01), ("p2", 0.02), ("p5", 0.05), ("p10", 0.10), ("p25", 0.25), ("p50", 0.50)),
        ),
        "id_val_by_source": id_val_by_source,
        "recommended_energy_threshold": round(energy_thresh, 4),
        "id_flagged_rate_at_thresh": round(float((id_energies > energy_thresh).mean()), 4),
        "id_uncertain_rate": round(float(((id_energies <= energy_thresh) & ((id_confs < min_confidence) | (id_margins < min_margin))).mean()), 4),
    }

    if (~correct_mask).any():
        err_m = ~correct_mask
        report["id_error_summary"] = {
            "count": int(err_m.sum()),
            "energy_median": round(float(np.median(id_energies[err_m])), 4),
            "energy_p75": round(float(np.quantile(id_energies[err_m], 0.75)), 4),
            "conf_median": round(float(np.median(id_confs[err_m])), 4),
            "margin_median": round(float(np.median(id_margins[err_m])), 4),
        }

    if pipan_val_m.any():
        pv_e, pv_c, pv_m = id_energies[pipan_val_m], id_confs[pipan_val_m], id_margins[pipan_val_m]
        report["pipan_val_check"] = {
            "count": int(pipan_val_m.sum()),
            "false_ood_rate": round(float((pv_e > energy_thresh).mean()), 4),
            "uncertain_rate": round(float(((pv_e <= energy_thresh) & ((pv_c < min_confidence) | (pv_m < min_margin))).mean()), 4),
            "max_energy": round(float(pv_e.max()), 4),
            "conf_min": round(float(pv_c.min()), 4),
            "margin_min": round(float(pv_m.min()), 4),
        }

    pt_e = pt_c = pt_mg = np.empty(0, dtype=np.float64)
    test_dir = val_dir.parent / "test_ds"
    if test_dir.is_dir():
        test_ds = datasets.ImageFolder(root=test_dir, transform=eval_transform)
        pt_m = _pipan_mask(test_ds)
        if pt_m.any():
            pi_test_paths = [Path(p) for (p, _), keep in zip(test_ds.samples, pt_m) if keep]
            pt_ds = _ImageFolderFlatDataset(pi_test_paths, eval_transform)
            pt_logits, _ = _collect_logits(pt2_mod, DataLoader(pt_ds, batch_size=32, shuffle=False, num_workers=0))
            pt_e = compute_energy_from_logits(pt_logits, temperature=temperature)
            pt_c, pt_mg = _compute_conf_and_margin(pt_logits)
            report["pipan_test_check"] = {
                "count": len(pt_e),
                "false_ood_rate": round(float((pt_e > energy_thresh).mean()), 4),
                "uncertain_rate": round(float(((pt_e <= energy_thresh) & ((pt_c < min_confidence) | (pt_mg < min_margin))).mean()), 4),
                "max_energy": round(float(pt_e.max()), 4),
                "conf_min": round(float(pt_c.min()), 4),
                "margin_min": round(float(pt_mg.min()), 4),
            }

    ood_energies = ood_confs = ood_margins = np.empty(0, dtype=np.float64)
    by_folder_rows: list[dict[str, Any]] = []
    ood_paths = _collect_ood_paths(realwaste_dir, DEFAULT_OOD_SUBDIRS)
    if ood_paths:
        e_list, c_list, m_list = [], [], []
        for sub in DEFAULT_OOD_SUBDIRS:
            sub_paths = _collect_ood_paths(realwaste_dir, (sub,))
            if not sub_paths:
                continue
            f_metrics, fe, fc, fm = _evaluate_folder_ood(
                pt2_mod, f"RealWaste/{sub}", sub_paths, eval_transform,
                id_energies, temperature, energy_thresh, min_confidence, min_margin,
            )
            by_folder_rows.append(f_metrics)
            e_list.append(fe)
            c_list.append(fc)
            m_list.append(fm)

        ood_energies = np.concatenate(e_list, axis=0)
        ood_confs = np.concatenate(c_list, axis=0)
        ood_margins = np.concatenate(m_list, axis=0)

        # Positive class (1) = OOD (higher energy), Negative class (0) = ID
        y_bin = np.concatenate([np.zeros(len(id_energies)), np.ones(len(ood_energies))])
        scores = np.concatenate([id_energies, ood_energies])
        auroc = float(roc_auc_score(y_bin, scores))
        fpr, tpr, _ = roc_curve(y_bin, scores)
        idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
        fpr95 = float(fpr[min(idx95, len(fpr) - 1)])

        report["ood_eval"] = {
            "ood_count": len(ood_energies),
            "ood_energy_mean": round(float(ood_energies.mean()), 4),
            "ood_energy_p10": round(float(np.quantile(ood_energies, 0.10)), 4),
            "ood_energy_p50": round(float(np.quantile(ood_energies, 0.50)), 4),
            "ood_conf_mean": round(float(ood_confs.mean()), 4),
            "ood_margin_mean": round(float(ood_margins.mean()), 4),
            "auroc_energy": round(auroc, 4),
            "fpr_at_95_ood_tpr": round(fpr95, 4),
            "ood_caught_by_energy": round(float((ood_energies > energy_thresh).mean()), 4),
            "ood_flagged_by_energy_or_margin": round(
                float(((ood_energies > energy_thresh) | (ood_confs < min_confidence) | (ood_margins < min_margin)).mean()),
                4,
            ),
            "by_folder": by_folder_rows,
        }

    if trashnet_dir is not None and trashnet_dir.is_dir():
        tn_rows = []
        for sub in DEFAULT_TRASHNET_OOD_SUBDIRS:
            sub_paths = _collect_ood_paths(trashnet_dir, (sub,))
            if not sub_paths:
                continue
            f_metrics, _, _, _ = _evaluate_folder_ood(
                pt2_mod, f"TrashNet/{sub}", sub_paths, eval_transform,
                id_energies, temperature, energy_thresh, min_confidence, min_margin,
            )
            tn_rows.append(f_metrics)
        if tn_rows:
            report["trashnet_ood_by_folder"] = tn_rows

    sweep_rows: list[dict[str, Any]] = []
    cm_pairs = [(0.60, 0.25), (0.55, 0.20), (0.52, 0.18)]
    cur_pair = (round(float(min_confidence), 4), round(float(min_margin), 4))
    if cur_pair not in cm_pairs:
        cm_pairs.append(cur_pair)
    tpr_targets = sorted({0.90, 0.95, 0.97, 0.98, 0.99, round(float(tpr_target), 4)})
    for t_target in tpr_targets:
        eth = float(np.quantile(correct_energies, t_target))
        for mc, mm in cm_pairs:
            row: dict[str, Any] = {
                "tpr_target": t_target,
                "energy_threshold": round(eth, 4),
                "min_confidence": mc,
                "min_margin": mm,
                "id_false_ood_rate": round(float((id_energies > eth).mean()), 4),
                "id_uncertain_rate": round(float(((id_energies <= eth) & ((id_confs < mc) | (id_margins < mm))).mean()), 4),
                "pipan_val_false_ood_rate": round(float((id_energies[pipan_val_m] > eth).mean()), 4) if pipan_val_m.any() else None,
                "pipan_test_false_ood_rate": round(float((pt_e > eth).mean()), 4) if len(pt_e) else None,
                "pipan_test_uncertain_rate": round(float(((pt_e <= eth) & ((pt_c < mc) | (pt_mg < mm))).mean()), 4) if len(pt_e) else None,
                "ood_caught_by_energy": round(float((ood_energies > eth).mean()), 4) if len(ood_energies) else None,
                "ood_flagged_by_energy_or_margin": round(
                    float(((ood_energies > eth) | (ood_confs < mc) | (ood_margins < mm)).mean()),
                    4,
                ) if len(ood_energies) else None,
            }
            sweep_rows.append(row)
    report["threshold_sweep"] = sweep_rows

    existing_ood = inf_cfg.get("ood") if isinstance(inf_cfg.get("ood"), dict) else {}
    ood_block = {
        "enabled": bool(apply_to_config or inf_cfg.get("ood_enabled") or existing_ood.get("enabled")),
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

    if return_arrays:
        arrays = {
            "id_energies": id_energies,
            "id_confs": id_confs,
            "id_margins": id_margins,
            "ood_energies": ood_energies,
            "ood_confs": ood_confs,
            "ood_margins": ood_margins,
            "pipan_test_energies": pt_e,
            "pipan_test_confs": pt_c,
            "pipan_test_margins": pt_mg,
        }
        return report, arrays
    return report


def save_ood_artifacts(report: dict[str, Any], arrays: dict[str, np.ndarray], out_dir: Path) -> list[Path]:
    """Write JSON/CSV OOD calibration reports and distribution plot to out_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    report_path = out_dir / "calibration_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    saved.append(report_path)

    sweep_rows = report.get("threshold_sweep") or []
    if sweep_rows:
        sweep_path = out_dir / "threshold_sweep.csv"
        with sweep_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sweep_rows)
        saved.append(sweep_path)

    folder_rows = list((report.get("ood_eval") or {}).get("by_folder") or []) + list(report.get("trashnet_ood_by_folder") or [])
    if folder_rows:
        folder_path = out_dir / "per_folder_ood_metrics.csv"
        with folder_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(folder_rows[0].keys()))
            writer.writeheader()
            writer.writerows(folder_rows)
        saved.append(folder_path)

    ood_cfg = report.get("ood_config") or {}
    id_e = arrays["id_energies"]
    id_c = arrays["id_confs"]
    id_m = arrays["id_margins"]
    ood_e = arrays["ood_energies"]
    ood_c = arrays["ood_confs"]
    ood_m = arrays["ood_margins"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [
        (axes[0], "Free Energy E(x) [higher = OOD]", id_e, ood_e, ood_cfg.get("energy_threshold")),
        (axes[1], "Top-1 Confidence (MSP)", id_c, ood_c, ood_cfg.get("min_confidence")),
        (axes[2], "Probability Margin (p1 - p2)", id_m, ood_m, ood_cfg.get("min_margin")),
    ]
    for ax, title, id_arr, ood_arr, thresh in panels:
        ax.hist(id_arr, bins=32, density=True, alpha=0.55, color="#2563eb", label=f"ID val (n={len(id_arr)})")
        if len(ood_arr):
            ax.hist(ood_arr, bins=32, density=True, alpha=0.45, color="#dc2626", label=f"OOD eval (n={len(ood_arr)})")
        if thresh is not None:
            ax.axvline(float(thresh), color="#111827", linestyle="--", linewidth=1.6, label=f"Threshold = {thresh}")
        ax.set_title(title)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.suptitle("WasteX OOD & Uncertainty Distributions (Energy, Confidence, Margin)", fontsize=12)
    plt.tight_layout()
    plot_path = out_dir / "energy_conf_margin_distributions.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(plot_path)
    return saved


def log_ood_to_mlflow(
    report: dict[str, Any],
    out_dir: Path,
    cfg_path: Path,
    run_id: str | None = None,
    tracking_uri: str | None = None,
    artifact_path: str = "ood_calibration",
) -> str:
    """Log Energy/Confidence/Margin metrics, params, and artifacts to an MLflow run."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    from mlflow.tracking import MlflowClient

    inf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    target_run_id = run_id or inf_cfg.get("mlflow_run_id")
    if not target_run_id:
        raise ValueError("No --mlflow-run-id provided and inference_config.json has no mlflow_run_id.")

    uri = tracking_uri or f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    existing_params = dict(client.get_run(target_run_id).data.params)

    ood_cfg = report.get("ood_config") or {}
    metrics: dict[str, float] = {
        "ood_energy_threshold": float(ood_cfg["energy_threshold"]),
        "ood_min_confidence": float(ood_cfg["min_confidence"]),
        "ood_min_margin": float(ood_cfg["min_margin"]),
        "ood_temperature": float(ood_cfg["temperature"]),
        "ood_tpr_target": float(ood_cfg["tpr_target"]),
        "ood_id_false_ood_rate": float(report["id_flagged_rate_at_thresh"]),
        "ood_id_uncertain_rate": float(report["id_uncertain_rate"]),
    }
    if "pipan_val_check" in report:
        pv = report["pipan_val_check"]
        metrics["ood_pipan_val_false_ood_rate"] = float(pv["false_ood_rate"])
        metrics["ood_pipan_val_uncertain_rate"] = float(pv["uncertain_rate"])
        metrics["ood_pipan_val_max_energy"] = float(pv["max_energy"])
    if "pipan_test_check" in report:
        pt = report["pipan_test_check"]
        metrics["ood_pipan_test_false_ood_rate"] = float(pt["false_ood_rate"])
        metrics["ood_pipan_test_uncertain_rate"] = float(pt["uncertain_rate"])
        metrics["ood_pipan_test_max_energy"] = float(pt["max_energy"])
    if "ood_eval" in report:
        oe = report["ood_eval"]
        metrics["ood_auroc_energy"] = float(oe["auroc_energy"])
        metrics["ood_fpr_at_95_tpr"] = float(oe["fpr_at_95_ood_tpr"])
        metrics["ood_caught_by_energy"] = float(oe["ood_caught_by_energy"])
        metrics["ood_flagged_by_energy_or_margin"] = float(oe["ood_flagged_by_energy_or_margin"])
        for row in oe.get("by_folder") or []:
            slug = row["folder"].lower().replace("/", "_").replace(" ", "_")
            metrics[f"ood_auroc_{slug}"] = float(row["auroc_energy"])
            metrics[f"ood_recall_{slug}"] = float(row["caught_by_energy_or_margin"])

    desired_params = {
        "ood_mode": str(ood_cfg.get("mode", "energy+margin")),
        "ood_action": str(ood_cfg.get("action", "hold_and_notify")),
        "ood_uncertain_action": str(ood_cfg.get("uncertain_action", "hold_and_notify")),
    }
    # MLflow params are immutable once logged on a run; only write params not already set cleanly
    new_params = {k: v for k, v in desired_params.items() if k not in existing_params}

    with mlflow.start_run(run_id=target_run_id):
        if new_params:
            mlflow.log_params(new_params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(out_dir), artifact_path=artifact_path)
        if cfg_path.is_file():
            mlflow.log_artifact(str(cfg_path), artifact_path="pi_export")

    return target_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate post-hoc Energy OOD thresholds for WasteX.")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "model.pt2")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "models" / "inference_config.json")
    parser.add_argument("--calibration-json", type=Path, default=REPO_ROOT / "hardware" / "calibration.json")
    parser.add_argument("--val-dir", type=Path, default=REPO_ROOT / "data" / "waste_4class_split" / "val_ds")
    parser.add_argument("--realwaste-dir", type=Path, default=REPO_ROOT / "data" / "RealWaste")
    parser.add_argument("--trashnet-dir", type=Path, default=REPO_ROOT / "data" / "trashnet")
    parser.add_argument("--tpr-target", type=float, default=0.97)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--min-margin", type=float, default=0.25)
    parser.add_argument("--action", choices=("hold_and_notify", "sort_and_flag"), default="hold_and_notify")
    parser.add_argument("--apply", action="store_true", help="Write calibrated OOD thresholds into inference_config.json and calibration.json")
    parser.add_argument("--save-dir", type=Path, default=None, help="Directory to save OOD calibration JSON/CSV/PNG artifacts")
    parser.add_argument("--log-mlflow", action="store_true", help="Log OOD metrics and artifacts to the MLflow run")
    parser.add_argument("--mlflow-run-id", type=str, default=None, help="Target MLflow run_id (defaults to mlflow_run_id in inference_config.json)")
    parser.add_argument("--mlflow-tracking-uri", type=str, default=None)
    args = parser.parse_args()

    need_artifacts = bool(args.save_dir is not None or args.log_mlflow)
    out = run_ood_calibration(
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
        trashnet_dir=args.trashnet_dir,
        return_arrays=need_artifacts,
    )
    if need_artifacts:
        res, arrays = out  # type: ignore[misc]
        if args.save_dir is not None:
            save_ood_artifacts(res, arrays, args.save_dir)
            if args.log_mlflow:
                run_id = log_ood_to_mlflow(res, args.save_dir, args.config, args.mlflow_run_id, args.mlflow_tracking_uri)
                res["mlflow_logged_run_id"] = run_id
        elif args.log_mlflow:
            with tempfile.TemporaryDirectory(prefix="wastex_ood_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                save_ood_artifacts(res, arrays, tmp_path)
                run_id = log_ood_to_mlflow(res, tmp_path, args.config, args.mlflow_run_id, args.mlflow_tracking_uri)
                res["mlflow_logged_run_id"] = run_id
    else:
        res = out  # type: ignore[assignment]
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
