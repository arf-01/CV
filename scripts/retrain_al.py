"""Replay fine-tuning & active learning pipeline for WasteX 4-class classification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightning as L
import matplotlib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as transforms
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from PIL import Image
from scipy.special import logsumexp
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
CLASSES = ("food_organics", "metal", "paper", "plastic")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
EXPERIMENT_NAME = "WasteX-4Class-Waste-Classification"
MODEL_NAME = "WasteXClassifier"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_status(status_path: Path | None, payload: dict[str, Any]) -> None:
    """Atomically write live retraining progress JSON for the FastAPI UI."""
    if status_path is None:
        return
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**payload, "updated_at": _utc_now_iso()}, indent=2), encoding="utf-8")
    tmp.replace(status_path)


def sync_active_learning_captures(
    al_dir: Path,
    dataset_dir: Path,
    classes: tuple[str, ...] = CLASSES,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Copy unseen approved AL captures into train_ds (and optional holdouts/val_ds|test_ds)."""
    existing_stems: set[str] = set()
    existing_md5s: set[str] = set()
    pi_counts_by_split: dict[str, dict[str, int]] = {}

    for split in ("train_ds", "val_ds", "test_ds"):
        pi_counts_by_split[split] = {}
        for cls in classes:
            cls_dir = dataset_dir / split / cls
            pi_files = sorted(cls_dir.glob("pi_*")) if cls_dir.is_dir() else []
            pi_counts_by_split[split][cls] = len(pi_files)
            for p in pi_files:
                existing_stems.add(f"{cls}/{p.stem}")
                existing_md5s.add(_file_md5(p))

    new_by_class: dict[str, int] = {c: 0 for c in classes}
    holdout_by_split: dict[str, int] = {"val_ds": 0, "test_ds": 0}
    already_synced: dict[str, int] = {c: 0 for c in classes}
    copied_files: list[str] = []

    def _sync_folder(src_dir: Path, target_split: str, cls: str) -> None:
        if not src_dir.is_dir():
            return
        dst_dir = dataset_dir / target_split / cls
        for src in sorted(src_dir.iterdir()):
            if not src.is_file() or src.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            target_stem = f"pi_{src.stem}"
            stem_key = f"{cls}/{target_stem}"
            src_md5 = _file_md5(src)
            if stem_key in existing_stems or src_md5 in existing_md5s:
                if target_split == "train_ds":
                    already_synced[cls] += 1
                continue

            dst = dst_dir / f"{target_stem}.jpg"
            if not dry_run:
                dst_dir.mkdir(parents=True, exist_ok=True)
                if src.suffix.lower() in {".jpg", ".jpeg"}:
                    shutil.copy2(src, dst)
                else:
                    with Image.open(src) as im:
                        im.convert("RGB").save(dst, format="JPEG", quality=92)
            existing_stems.add(stem_key)
            existing_md5s.add(src_md5)
            if target_split == "train_ds":
                new_by_class[cls] += 1
            else:
                holdout_by_split[target_split] += 1
            copied_files.append(f"{target_split}/{cls}/{dst.name}")
            pi_counts_by_split[target_split][cls] += 1

    for cls in classes:
        _sync_folder(al_dir / cls, "train_ds", cls)
        for hold_split in ("val_ds", "test_ds"):
            _sync_folder(al_dir / "holdouts" / hold_split / cls, hold_split, cls)

    return {
        "dry_run": dry_run,
        "new_total": sum(new_by_class.values()),
        "holdout_new_total": sum(holdout_by_split.values()),
        "holdout_by_split": holdout_by_split,
        "new_by_class": new_by_class,
        "already_synced_by_class": already_synced,
        "train_pi_counts_after": pi_counts_by_split["train_ds"],
        "val_pi_counts_locked": pi_counts_by_split["val_ds"],
        "test_pi_counts_locked": pi_counts_by_split["test_ds"],
        "copied_files": copied_files,
    }


def run_dvc_snapshot(repo_root: Path) -> dict[str, Any]:
    """Snapshot AL and split datasets with DVC and push to configured remote if reachable."""
    dvc_exe = Path(sys.executable).parent / ("dvc.exe" if os.name == "nt" else "dvc")
    dvc_cmd = str(dvc_exe) if dvc_exe.is_file() else "dvc"
    try:
        add_res = subprocess.run(
            [dvc_cmd, "add", "data/active_learning_labeled", "data/waste_4class_split"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if add_res.returncode != 0:
            return {"ran": True, "pushed": False, "detail": f"dvc add failed: {add_res.stderr.strip()[:200]}"}
        push_res = subprocess.run(
            [dvc_cmd, "push"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if push_res.returncode != 0:
            return {"ran": True, "pushed": False, "detail": f"dvc add ok; push skipped ({push_res.stderr.strip()[:160]})"}
        return {"ran": True, "pushed": True, "detail": "dvc add + dvc push complete"}
    except Exception as exc:
        return {"ran": False, "pushed": False, "detail": f"dvc snapshot skipped: {exc}"}


def resolve_base_checkpoint(
    repo_root: Path,
    tracking_uri: str,
    explicit_ckpt: Path | None = None,
) -> tuple[Path, str | None, str]:
    """Locate the current approved or latest champion .ckpt file."""
    if explicit_ckpt is not None:
        if not explicit_ckpt.is_file():
            raise FileNotFoundError(f"Explicit checkpoint not found: {explicit_ckpt}")
        return explicit_ckpt, None, "explicit"

    run_id: str | None = None
    version_tag = "unknown"
    manifest_p = repo_root / "models" / "approved" / "manifest.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        run_id = manifest.get("mlflow_run_id")
        version_tag = str(manifest.get("version") or (run_id[:8] if run_id else "approved"))

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    if not run_id:
        versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
        if not versions:
            raise RuntimeError(f"No registered versions found for '{MODEL_NAME}'.")
        latest = max(versions, key=lambda v: int(v.version))
        run_id = latest.run_id
        version_tag = f"v{latest.version}"

    if run_id:
        short_id = run_id[:8]
        ckpt_root = repo_root / "checkpoints"
        if ckpt_root.is_dir():
            local_matches = sorted(ckpt_root.glob(f"*{short_id}*/*.ckpt"))
            if local_matches:
                return local_matches[0], run_id, version_tag

        artifacts = [
            a.path
            for a in client.list_artifacts(run_id, "checkpoints")
            if not a.is_dir and a.path.lower().endswith(".ckpt")
        ]
        if artifacts:
            dl_path = Path(client.download_artifacts(run_id, artifacts[0]))
            return dl_path, run_id, version_tag

    raise FileNotFoundError(f"Could not find a .ckpt for run_id={run_id}.")


def compute_nll_and_ece_from_logits(logits: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Compute Negative Log-Likelihood and Expected Calibration Error from raw logits."""
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    nll = float(-log_probs[np.arange(len(labels)), labels].mean())
    probs = np.exp(log_probs)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences <= bins[i + 1]) if i == 0 else (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            ece += float(np.abs(accuracies[mask].mean() - confidences[mask].mean()) * mask.mean())
    return nll, float(ece)


def build_mobilenet_v3(backbone: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Create a MobileNetV3 model with a 4-class raw-logits classifier head."""
    if backbone == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_large(weights=weights)
    elif backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    in_features = net.classifier[3].in_features
    net.classifier[3] = nn.Linear(in_features, num_classes)
    return net


class WasteClassifier(L.LightningModule):
    """MobileNetV3 waste classifier outputting raw unnormalized logits."""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "mobilenet_v3_large",
        head_lr: float = 3e-5,
        backbone_lr: float = 1e-5,
        weight_decay: float = 1e-3,
        label_smoothing: float = 0.05,
        unfreeze_last_blocks: int = 8,
        max_epochs: int = 6,
        pretrained: bool = False,
        logitnorm_tau: float = 0.0,
        oe_weight: float = 0.0,
        energy_weight: float = 0.0,
        energy_m_in: float = -3.5,
        energy_m_out: float = -1.5,
        status_path: Path | None = None,
        status_base: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["status_path", "status_base"])
        self._status_path = status_path
        self._status_base = dict(status_base or {})

        self.model = build_mobilenet_v3(backbone, num_classes, pretrained=pretrained)
        self._apply_freeze_policy()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

        self._train_losses: list[float] = []
        self._train_correct = 0
        self._train_total = 0
        self._val_losses: list[float] = []
        self._val_logits: list[np.ndarray] = []
        self._val_targets: list[np.ndarray] = []
        self._epoch_t0: float | None = None
        self.epoch_history: list[dict[str, float]] = []

    def _apply_freeze_policy(self) -> None:
        n_unfrozen = int(self.hparams.unfreeze_last_blocks)
        for p in self.model.parameters():
            p.requires_grad = False
        for p in self.model.classifier.parameters():
            p.requires_grad = True
        if n_unfrozen > 0:
            for block in self.model.features[-n_unfrozen:]:
                for p in block.parameters():
                    p.requires_grad = True

    def load_weights_from_ckpt(self, ckpt_path: Path) -> None:
        """Load trained weights from a Lightning checkpoint while keeping new AL hyperparameters."""
        data = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = data.get("state_dict") or data
        model_sd = {k[len("model.") :]: v for k, v in sd.items() if k.startswith("model.")}
        if not model_sd:
            model_sd = sd
        self.model.load_state_dict(model_sd, strict=True)
        self._apply_freeze_policy()

    def train(self, mode: bool = True):
        super().train(mode)
        n_unfrozen = int(self.hparams.unfreeze_last_blocks)
        frozen_upto = max(0, len(self.model.features) - n_unfrozen)
        for i in range(frozen_upto):
            self.model.features[i].eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def on_train_epoch_start(self) -> None:
        self._epoch_t0 = time.perf_counter()
        self._train_losses.clear()
        self._train_correct = 0
        self._train_total = 0

    def training_step(self, batch, batch_idx):
        if isinstance(batch[0], (tuple, list)):
            (x, y), x_ood = batch
        else:
            x, y = batch
            x_ood = None

        logits = self(x)
        tau = float(getattr(self.hparams, "logitnorm_tau", 0.0) or 0.0)
        if tau > 0.0:
            norms = torch.linalg.norm(logits, dim=1, keepdim=True).clamp_min(1e-6)
            loss_id = F.cross_entropy(
                logits / (norms * tau),
                y,
                label_smoothing=float(self.hparams.label_smoothing),
            )
        else:
            loss_id = self.criterion(logits, y)

        loss = loss_id
        oe_w = float(getattr(self.hparams, "oe_weight", 0.0) or 0.0)
        e_w = float(getattr(self.hparams, "energy_weight", 0.0) or 0.0)
        if x_ood is not None and (oe_w > 0.0 or e_w > 0.0):
            z_ood = self(x_ood)
            loss_oe = -(F.log_softmax(z_ood, dim=1).mean())
            e_id = -torch.logsumexp(logits, dim=1)
            e_ood = -torch.logsumexp(z_ood, dim=1)
            m_in = float(getattr(self.hparams, "energy_m_in", -3.5))
            m_out = float(getattr(self.hparams, "energy_m_out", -1.5))
            loss_energy = F.relu(e_id - m_in).pow(2).mean() + F.relu(m_out - e_ood).pow(2).mean()
            loss = loss_id + oe_w * loss_oe + e_w * loss_energy
            self.log("train_oe_loss", loss_oe, on_step=False, on_epoch=True, batch_size=x_ood.size(0))
            self.log("train_energy_loss", loss_energy, on_step=False, on_epoch=True, batch_size=x.size(0))

        preds = logits.argmax(dim=1)
        bs = x.size(0)
        self._train_losses.append(float(loss_id.detach()) * bs)
        self._train_correct += int((preds == y).sum().item())
        self._train_total += bs
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train_acc", (preds == y).float().mean(), on_step=False, on_epoch=True, batch_size=bs)
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_losses.clear()
        self._val_logits.clear()
        self._val_targets.clear()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        bs = x.size(0)
        self._val_losses.append(float(loss.detach()) * bs)
        self._val_logits.append(logits.detach().cpu().numpy())
        self._val_targets.append(y.detach().cpu().numpy())
        self.log("val_loss", loss, on_step=False, on_epoch=True, batch_size=bs)
        self.log("val_acc", (logits.argmax(dim=1) == y).float().mean(), on_step=False, on_epoch=True, batch_size=bs)

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking or not self._val_logits:
            return
        val_logits = np.concatenate(self._val_logits, axis=0)
        val_targets = np.concatenate(self._val_targets, axis=0)
        val_preds = val_logits.argmax(axis=1)
        val_acc = float((val_preds == val_targets).mean())
        val_loss = float(sum(self._val_losses) / len(val_targets))
        val_macro_f1 = float(f1_score(val_targets, val_preds, average="macro", zero_division=0))
        val_raw_nll, val_raw_ece = compute_nll_and_ece_from_logits(val_logits, val_targets)
        epoch_duration_s = float(time.perf_counter() - self._epoch_t0) if self._epoch_t0 is not None else 0.0

        self.log("val_macro_f1", val_macro_f1, on_step=False, on_epoch=True)
        self.log("val_raw_nll", val_raw_nll, on_step=False, on_epoch=True)
        self.log("val_raw_ece", val_raw_ece, on_step=False, on_epoch=True)
        self.log("epoch_duration_s", epoch_duration_s, on_step=False, on_epoch=True)

        train_loss = float(sum(self._train_losses) / self._train_total) if self._train_total else float("nan")
        train_acc = float(self._train_correct / self._train_total) if self._train_total else float("nan")
        row = {
            "epoch": int(self.current_epoch),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_raw_nll": val_raw_nll,
            "val_raw_ece": val_raw_ece,
            "epoch_duration_s": epoch_duration_s,
        }
        self.epoch_history.append(row)
        print(
            f"[EPOCH {row['epoch'] + 1}/{int(self.hparams.max_epochs)}] "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f} "
            f"val_loss={val_loss:.4f} ({epoch_duration_s:.1f}s)",
            flush=True,
        )
        write_status(
            self._status_path,
            {
                **self._status_base,
                "state": "running",
                "phase": "training",
                "current_epoch": row["epoch"] + 1,
                "total_epochs": int(self.hparams.max_epochs),
                "latest_epoch_metrics": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in row.items()},
            },
        )

    def configure_optimizers(self):
        head_params = [p for p in self.model.classifier.parameters() if p.requires_grad]
        backbone_params = [p for p in self.model.features.parameters() if p.requires_grad]
        param_groups = [{"params": head_params, "lr": float(self.hparams.head_lr)}]
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": float(self.hparams.backbone_lr)})
        optimizer = optim.AdamW(param_groups, weight_decay=float(self.hparams.weight_decay))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(self.hparams.max_epochs), eta_min=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class _FlatImageDataset(Dataset):
    """Unlabeled OOD image dataset returning transformed tensors only."""

    def __init__(self, paths: list[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            return self.transform(im.convert("RGB"))


class PairedOELoader:
    """Pair each ID training batch with a balanced Outlier Exposure OOD batch."""

    def __init__(self, id_loader: DataLoader, oe_loader: DataLoader) -> None:
        self.id_loader = id_loader
        self.oe_loader = oe_loader

    def __len__(self) -> int:
        return len(self.id_loader)

    def __iter__(self):
        oe_it = iter(self.oe_loader)
        for id_batch in self.id_loader:
            try:
                oe_batch = next(oe_it)
            except StopIteration:
                oe_it = iter(self.oe_loader)
                oe_batch = next(oe_it)
            yield id_batch, oe_batch


def build_oe_loader(
    oe_dir: Path,
    transform,
    batch_size: int,
    epoch_budget: int,
) -> tuple[DataLoader, dict[str, Any]]:
    """Build 50/50 PanOOD + raw non-glass OOD loader, strictly excluding all glass images."""
    panood_files: list[Path] = []
    panood_sub = oe_dir / "panood"
    if panood_sub.is_dir():
        panood_files = [
            p for p in sorted(panood_sub.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

    raw_files: list[Path] = []
    raw_counts: dict[str, int] = {}
    for base_root, folders in (
        (REPO_ROOT / "data" / "RealWaste", ("Cardboard", "Textile Trash", "Miscellaneous Trash", "Vegetation")),
        (REPO_ROOT / "data" / "TrashNet", ("cardboard", "trash")),
    ):
        for folder in folders:
            d = base_root / folder
            if not d.is_dir():
                continue
            files = [p for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            raw_files.extend(files)
            raw_counts[f"{base_root.name}/{folder}"] = len(files)

    all_paths = panood_files + raw_files
    if not all_paths:
        raise FileNotFoundError(f"No non-glass OE images found in {oe_dir} or RealWaste/TrashNet.")
    for p in all_paths:
        rel_str = str(p.relative_to(REPO_ROOT)).lower()
        if "/glass/" in rel_str or "\\glass\\" in rel_str or p.name.lower().startswith(("glass", "panood_glass")):
            raise ValueError(f"Glass image forbidden in OE dataset: {p}")

    weights = np.zeros(len(all_paths), dtype=np.float64)
    n_pan, n_raw = len(panood_files), len(raw_files)
    pan_share = 0.50 if (n_pan > 0 and n_raw > 0) else (1.0 if n_pan > 0 else 0.0)
    raw_share = 1.0 - pan_share
    if n_pan > 0:
        weights[:n_pan] = pan_share / n_pan
    if n_raw > 0:
        weights[n_pan:] = raw_share / n_raw
    weights /= weights.sum()

    ds = _FlatImageDataset(all_paths, transform)
    sampler = WeightedRandomSampler(weights=torch.from_numpy(weights), num_samples=epoch_budget, replacement=True)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    return loader, {
        "panood_count": n_pan,
        "raw_non_glass_total": n_raw,
        "raw_by_folder": raw_counts,
        "pan_share": pan_share,
    }


def build_domain_sampler(
    train_ds: datasets.ImageFolder,
    pi_share: float,
    pancomp_share: float,
    epoch_budget: int,
) -> tuple[WeightedRandomSampler, dict[str, Any]]:
    """Build domain-balanced and class-balanced replay sampler across PiPan/PanComp/Base."""
    num_classes = len(train_ds.classes)
    train_is_pi = np.array([Path(p).name.startswith("pi_") for p, _ in train_ds.samples])
    train_is_pancomp = np.array([Path(p).name.startswith("panrw_") for p, _ in train_ds.samples])
    train_is_base = ~(train_is_pi | train_is_pancomp)
    targets = np.array(train_ds.targets)

    pi_counts = np.bincount(targets[train_is_pi], minlength=num_classes)
    pancomp_counts = np.bincount(targets[train_is_pancomp], minlength=num_classes)
    base_counts = np.bincount(targets[train_is_base], minlength=num_classes)

    act_pi = pi_share if train_is_pi.any() else 0.0
    act_pancomp = pancomp_share if train_is_pancomp.any() else 0.0
    act_base = max(0.0, 1.0 - act_pi - act_pancomp)

    weights = np.zeros(len(train_ds), dtype=np.float64)
    for idx in range(len(train_ds)):
        c = int(targets[idx])
        if train_is_pi[idx]:
            weights[idx] = (act_pi / num_classes) / max(int(pi_counts[c]), 1)
        elif train_is_pancomp[idx]:
            weights[idx] = (act_pancomp / num_classes) / max(int(pancomp_counts[c]), 1)
        else:
            weights[idx] = (act_base / num_classes) / max(int(base_counts[c]), 1)
    weights /= weights.sum()

    budget = epoch_budget if epoch_budget > 0 else int((~train_is_pancomp).sum())
    sampler = WeightedRandomSampler(weights=torch.from_numpy(weights), num_samples=budget, replacement=True)
    meta = {
        "train_total": len(train_ds),
        "pi_total": int(train_is_pi.sum()),
        "pancomp_total": int(train_is_pancomp.sum()),
        "base_total": int(train_is_base.sum()),
        "pi_by_class": dict(zip(train_ds.classes, pi_counts.tolist())),
        "epoch_budget": budget,
        "shares": {"pi": act_pi, "pancomp": act_pancomp, "base": act_base},
    }
    return sampler, meta


def _source_from_path(path_str: str) -> str:
    name = Path(path_str).name
    if name.startswith("rw_"):
        return "RealWaste"
    if name.startswith("tn_"):
        return "TrashNet"
    return "PiPan"


def evaluate_dataset(
    core_model: nn.Module,
    dataset: datasets.ImageFolder,
    loader: DataLoader,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run deterministic evaluation on a locked split and compute source-sliced metrics."""
    core_model.eval()
    logits_list, targets_list = [], []
    with torch.inference_mode():
        for imgs, labels in loader:
            logits_list.append(core_model(imgs).cpu().numpy())
            targets_list.append(labels.cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    y_true = np.concatenate(targets_list, axis=0)
    y_pred = logits.argmax(axis=1)

    nll, ece = compute_nll_and_ece_from_logits(logits, y_true)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float((y_pred == y_true).mean())

    sources = np.array([_source_from_path(p) for p, _ in dataset.samples])
    by_src: dict[str, dict[str, float | int]] = {}
    for src_name in ("RealWaste", "TrashNet", "PiPan"):
        m = sources == src_name
        if m.any():
            by_src[src_name] = {
                "count": int(m.sum()),
                "acc": round(float((y_pred[m] == y_true[m]).mean()), 4),
                "macro_f1": round(float(f1_score(y_true[m], y_pred[m], average="macro", zero_division=0)), 4),
            }

    summary = {
        "count": len(y_true),
        "acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "raw_nll": round(nll, 4),
        "raw_ece": round(ece, 4),
        "errors": int((y_pred != y_true).sum()),
        "by_source": by_src,
    }
    return summary, logits, y_true


def _carry_and_recalibrate_ood(
    models_dir: Path,
    val_logits: np.ndarray | None,
    val_targets: np.ndarray | None,
) -> dict[str, Any] | None:
    """If OOD gating was active before retraining, recalibrate Energy threshold on the new val logits."""
    prev_cfg: dict[str, Any] = {}
    for candidate_p in (models_dir / "inference_config.json", models_dir / "approved" / "inference_config.json"):
        if candidate_p.is_file():
            try:
                prev_cfg = json.loads(candidate_p.read_text(encoding="utf-8"))
                if prev_cfg.get("ood_enabled") or (prev_cfg.get("ood") or {}).get("enabled"):
                    break
            except Exception:
                prev_cfg = {}

    prev_ood = prev_cfg.get("ood") if isinstance(prev_cfg.get("ood"), dict) else None
    enabled = bool(prev_cfg.get("ood_enabled") or (prev_ood and prev_ood.get("enabled")))
    if not enabled or val_logits is None or val_targets is None:
        return None

    temp = max(float((prev_ood or {}).get("temperature", 1.0)), 1e-4)
    tpr_target = float((prev_ood or {}).get("tpr_target", 0.97))
    energies = (-temp * logsumexp(val_logits / temp, axis=1)).astype(np.float64)
    correct = val_logits.argmax(axis=1) == val_targets
    ref_energies = energies[correct] if correct.any() else energies
    e_thresh = round(float(np.quantile(ref_energies, tpr_target)), 4)

    return {
        "enabled": True,
        "mode": str((prev_ood or {}).get("mode", "energy+margin")),
        "tpr_target": tpr_target,
        "temperature": temp,
        "energy_threshold": e_thresh,
        "min_confidence": float((prev_ood or {}).get("min_confidence", 0.60)),
        "min_margin": float((prev_ood or {}).get("min_margin", 0.25)),
        "action": str((prev_ood or {}).get("action", "hold_and_notify")),
        "uncertain_action": str((prev_ood or {}).get("uncertain_action", "hold_and_notify")),
        "calibrated_at": _utc_now_iso(),
    }


def export_pt2_and_verify(
    core_model: nn.Module,
    test_loader: DataLoader,
    expected_logits: np.ndarray,
    pt2_path: Path,
    cfg_path: Path,
    class_names: list[str],
    class_to_idx: dict[str, int],
    run_id: str,
    val_logits: np.ndarray | None = None,
    val_targets: np.ndarray | None = None,
) -> tuple[float, float, dict[str, Any] | None]:
    """Export raw-logits model.pt2 and verify < 1e-4 dynamic-batch numerical parity."""
    pt2_path.parent.mkdir(parents=True, exist_ok=True)
    recalibrated_ood = _carry_and_recalibrate_ood(pt2_path.parent, val_logits, val_targets)
    if pt2_path.is_file():
        shutil.copy2(pt2_path, pt2_path.parent / "prev_candidate.pt2")
    if cfg_path.is_file():
        shutil.copy2(cfg_path, cfg_path.parent / "prev_inference_config.json")

    core_model = core_model.eval().cpu()
    batch_dim = torch.export.Dim("batch", min=1, max=128)
    exported = torch.export.export(
        core_model,
        (torch.zeros(2, 3, 224, 224),),
        dynamic_shapes={"x": {0: batch_dim}},
    )
    torch.export.save(exported, str(pt2_path))
    loaded = torch.export.load(str(pt2_path)).module()

    pt2_logits_list = []
    with torch.inference_mode():
        for imgs, _ in test_loader:
            pt2_logits_list.append(loaded(imgs).numpy())
    pt2_logits = np.concatenate(pt2_logits_list, axis=0)

    max_diff = float(np.max(np.abs(pt2_logits - expected_logits)))
    if max_diff >= 1e-4:
        raise RuntimeError(f".pt2 raw-logit parity check failed: max_diff={max_diff}")
    size_mb = round(pt2_path.stat().st_size / (1024 * 1024), 4)

    inf_cfg: dict[str, Any] = {
        "architecture": "MobileNetV3-Large",
        "backbone": "mobilenet_v3_large",
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "input_size": [224, 224],
        "color_space": "RGB",
        "normalization": {"mean": MEAN, "std": STD},
        "output_type": "raw_logits",
        "ood_enabled": bool(recalibrated_ood),
        "mlflow_run_id": run_id,
    }
    if recalibrated_ood is not None:
        h = hashlib.sha256()
        with pt2_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        recalibrated_ood["model_sha256"] = h.hexdigest()
        inf_cfg["ood"] = recalibrated_ood
    cfg_path.write_text(json.dumps(inf_cfg, indent=2), encoding="utf-8")

    return max_diff, size_mb, recalibrated_ood


def run_retraining(args: argparse.Namespace) -> dict[str, Any]:
    """Run sync, replay or full training, golden evaluation, MLflow logging, and .pt2 export."""
    L.seed_everything(args.seed, workers=True)
    torch.set_num_threads(os.cpu_count() or 4)

    dataset_dir = args.dataset.resolve()
    al_dir = args.al_dir.resolve()
    models_dir = args.models_dir.resolve()
    eval_dir = args.eval_dir.resolve()
    eval_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
    artifact_root = (REPO_ROOT / "mlruns").resolve().as_uri()

    status_base = {"mode": args.mode, "started_at": _utc_now_iso()}
    write_status(args.status_file, {**status_base, "state": "running", "phase": "syncing_data"})

    sync_info = sync_active_learning_captures(al_dir, dataset_dir, dry_run=args.dry_run)
    print("SYNC_INFO:", json.dumps(sync_info, indent=2), flush=True)

    dvc_info: dict[str, Any] = {"ran": False, "pushed": False, "detail": "disabled"}
    if args.dvc_snapshot and not args.dry_run:
        write_status(args.status_file, {**status_base, "state": "running", "phase": "dvc_snapshot"})
        dvc_info = run_dvc_snapshot(REPO_ROOT)
        print("DVC_INFO:", json.dumps(dvc_info), flush=True)

    train_transform = transforms.Compose([
        transforms.RandomRotation(degrees=180, fill=(210, 210, 210)),
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.80, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    train_ds = datasets.ImageFolder(root=dataset_dir / "train_ds", transform=train_transform)
    val_ds = datasets.ImageFolder(root=dataset_dir / "val_ds", transform=eval_transform)
    test_ds = datasets.ImageFolder(root=dataset_dir / "test_ds", transform=eval_transform)
    assert train_ds.class_to_idx == val_ds.class_to_idx == test_ds.class_to_idx
    class_names = list(train_ds.classes)
    num_classes = len(class_names)

    is_replay = args.mode == "replay"
    epochs = int(args.epochs or (6 if is_replay else 25))
    budget = int(args.budget or (1600 if is_replay else 0))
    pi_share = float(args.pi_share if args.pi_share is not None else (0.16 if is_replay else 0.12))
    pancomp_share = 0.24
    head_lr = 3e-5 if is_replay else 2e-4
    backbone_lr = 1e-5 if is_replay else 5e-5

    sampler, sampler_meta = build_domain_sampler(train_ds, pi_share, pancomp_share, budget)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    base_ckpt_path, base_run_id, base_version = resolve_base_checkpoint(
        REPO_ROOT, tracking_uri, explicit_ckpt=args.base_ckpt
    )
    print(f"BASE_CKPT: {base_ckpt_path} (version={base_version}, run={base_run_id})", flush=True)

    model = WasteClassifier(
        num_classes=num_classes,
        backbone="mobilenet_v3_large",
        head_lr=head_lr,
        backbone_lr=backbone_lr,
        weight_decay=1e-3,
        label_smoothing=0.05,
        unfreeze_last_blocks=8,
        max_epochs=epochs,
        pretrained=not is_replay,
        logitnorm_tau=float(getattr(args, "logitnorm_tau", 0.0) or 0.0),
        oe_weight=float(getattr(args, "oe_weight", 0.0) or 0.0) if args.oe_dir else 0.0,
        energy_weight=float(getattr(args, "energy_weight", 0.0) or 0.0) if args.oe_dir else 0.0,
        energy_m_in=float(getattr(args, "energy_m_in", -3.5)),
        energy_m_out=float(getattr(args, "energy_m_out", -1.5)),
        status_path=args.status_file,
        status_base={**status_base, "base_version": base_version, "new_al_synced": sync_info["new_total"]},
    )
    if is_replay:
        model.load_weights_from_ckpt(base_ckpt_path)

    fit_train_loader: Any = train_loader
    oe_meta: dict[str, Any] | None = None
    if args.oe_dir is not None:
        oe_loader, oe_meta = build_oe_loader(
            args.oe_dir.resolve(), train_transform, args.batch_size, sampler_meta["epoch_budget"]
        )
        fit_train_loader = PairedOELoader(train_loader, oe_loader)
        print("OE_META:", json.dumps(oe_meta), flush=True)

    if args.dry_run:
        batch_x, _ = next(iter(train_loader))
        with torch.inference_mode():
            sample_out = model(batch_x[:2]).numpy()
        dry_report = {
            "dry_run": True,
            "sync_info": sync_info,
            "sampler_meta": sampler_meta,
            "base_ckpt": str(base_ckpt_path),
            "base_version": base_version,
            "sample_logits_shape": list(sample_out.shape),
            "epochs_planned": epochs,
        }
        if args.eval_baseline:
            write_status(args.status_file, {**status_base, "state": "running", "phase": "dry_run_eval"})
            val_sum, _, _ = evaluate_dataset(model.model, val_ds, val_loader)
            dry_report["baseline_val_summary"] = val_sum
        write_status(args.status_file, {**status_base, "state": "idle", "phase": "dry_run_ok", "dry_report": dry_report})
        return dry_report

    write_status(args.status_file, {**status_base, "state": "running", "phase": "evaluating_baseline", "total_epochs": epochs})
    base_val_sum, _, _ = evaluate_dataset(model.model, val_ds, val_loader)
    base_test_sum, _, _ = evaluate_dataset(model.model, test_ds, test_loader)
    print(f"BASELINE -> val_f1={base_val_sum['macro_f1']} | test_acc={base_test_sum['acc']} | test_f1={base_test_sum['macro_f1']} | pipan={base_test_sum['by_source'].get('PiPan')}", flush=True)

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    if client.get_experiment_by_name(EXPERIMENT_NAME) is None:
        client.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_root)

    run_name = f"mobilenetv3-large-al-{args.mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    mlflow_logger = MLFlowLogger(
        experiment_name=EXPERIMENT_NAME,
        run_name=run_name,
        tracking_uri=tracking_uri,
        artifact_location=artifact_root,
        log_model=False,
        synchronous=True,
        tags={
            "model_family": "mobilenet_v3_large",
            "task": "waste_classification",
            "training_mode": f"active_learning_{args.mode}",
            "base_run_id": str(base_run_id or ""),
            "outputs": "raw_logits",
        },
    )

    ckpt_dir = REPO_ROOT / "checkpoints" / f"{run_name}-{mlflow_logger.run_id[:8]}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(dirpath=ckpt_dir, monitor="val_loss", mode="min", save_top_k=1, filename="best-{epoch:02d}-{val_loss:.3f}")
    early_stop = EarlyStopping(monitor="val_loss", patience=max(4, epochs), mode="min")
    lr_mon = LearningRateMonitor(logging_interval="epoch")

    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        max_epochs=epochs,
        logger=mlflow_logger,
        callbacks=[ckpt_cb, early_stop, lr_mon],
        log_every_n_steps=10,
        enable_progress_bar=False,
    )

    t0 = time.perf_counter()
    trainer.fit(model, train_dataloaders=fit_train_loader, val_dataloaders=val_loader)
    train_minutes = round((time.perf_counter() - t0) / 60.0, 3)

    if not ckpt_cb.best_model_path:
        raise RuntimeError("Training completed without a best checkpoint.")

    write_status(args.status_file, {**status_base, "state": "running", "phase": "evaluating_candidate"})
    best_pl = WasteClassifier.load_from_checkpoint(str(ckpt_cb.best_model_path), map_location="cpu")
    best_core = best_pl.model.eval().cpu()

    cand_val_sum, val_logits, val_targets = evaluate_dataset(best_core, val_ds, val_loader)
    cand_test_sum, test_logits, y_true = evaluate_dataset(best_core, test_ds, test_loader)
    y_pred = test_logits.argmax(axis=1)

    report_dict = classification_report(
        y_true, y_pred, labels=np.arange(num_classes), target_names=class_names, output_dict=True, zero_division=0
    )
    (eval_dir / "classification_report.json").write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
    (eval_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "created_at": _utc_now_iso(),
                "mode": args.mode,
                "train_size": len(train_ds),
                "val_size": len(val_ds),
                "test_size": len(test_ds),
                "sampler_meta": sampler_meta,
                "sync_info": sync_info,
                "dvc_info": dvc_info,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(model.epoch_history).to_csv(eval_dir / "epoch_metrics.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    fig_cm, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", values_format="d", xticks_rotation=45, colorbar=False
    )
    ax.set_title(f"AL ({args.mode}) Candidate Test Confusion Matrix")
    plt.tight_layout()
    fig_cm.savefig(eval_dir / "confusion_matrix_al_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    base_pi_acc = float(base_test_sum["by_source"].get("PiPan", {}).get("acc", 0.0))
    cand_pi_acc = float(cand_test_sum["by_source"].get("PiPan", {}).get("acc", 0.0))
    gate_passed = (
        cand_val_sum["macro_f1"] >= base_val_sum["macro_f1"] - 0.005
        and cand_test_sum["macro_f1"] >= base_test_sum["macro_f1"] - 0.005
        and cand_pi_acc >= base_pi_acc - 0.05
    )

    max_diff, pt2_mb, recalibrated_ood = export_pt2_and_verify(
        best_core,
        test_loader,
        test_logits,
        models_dir / "model.pt2",
        models_dir / "inference_config.json",
        class_names,
        train_ds.class_to_idx,
        mlflow_logger.run_id,
        val_logits=val_logits,
        val_targets=val_targets,
    )

    with mlflow.start_run(run_id=mlflow_logger.run_id):
        mlflow.log_params({
            "training_mode": f"al_{args.mode}",
            "base_run_id": str(base_run_id or ""),
            "base_version": base_version,
            "epochs": epochs,
            "epoch_budget": sampler_meta["epoch_budget"],
            "head_lr": head_lr,
            "backbone_lr": backbone_lr,
            "pi_share": sampler_meta["shares"]["pi"],
            "new_al_synced_total": sync_info["new_total"],
            "new_al_synced_by_class": json.dumps(sync_info["new_by_class"]),
            "train_pi_counts": json.dumps(sampler_meta["pi_by_class"]),
            "dvc_snapshot": dvc_info.get("detail", "disabled"),
            "logitnorm_tau": float(getattr(args, "logitnorm_tau", 0.0) or 0.0),
            "oe_weight": float(getattr(args, "oe_weight", 0.0) or 0.0) if args.oe_dir else 0.0,
            "energy_weight": float(getattr(args, "energy_weight", 0.0) or 0.0) if args.oe_dir else 0.0,
            "oe_meta": json.dumps(oe_meta) if oe_meta else "disabled",
            "gate_passed": gate_passed,
        })
        mlflow.log_metrics({
            "total_train_minutes": train_minutes,
            "base_val_macro_f1": base_val_sum["macro_f1"],
            "cand_val_macro_f1": cand_val_sum["macro_f1"],
            "base_test_acc": base_test_sum["acc"],
            "test_acc": cand_test_sum["acc"],
            "base_test_macro_f1": base_test_sum["macro_f1"],
            "test_macro_f1": cand_test_sum["macro_f1"],
            "base_test_acc_pipan": base_pi_acc,
            "test_acc_pipan": cand_pi_acc,
            "test_raw_nll": cand_test_sum["raw_nll"],
            "test_raw_ece": cand_test_sum["raw_ece"],
            "pt2_parity_max_diff": max_diff,
            "pt2_size_mb": pt2_mb,
        })
        mlflow.log_artifacts(str(eval_dir), artifact_path="evaluation")
        mlflow.log_artifact(str(ckpt_cb.best_model_path), artifact_path="checkpoints")
        mlflow.log_artifact(str(models_dir / "model.pt2"), artifact_path="pi_export")
        mlflow.log_artifact(str(models_dir / "inference_config.json"), artifact_path="pi_export")

        sample_np = np.zeros((1, 3, 224, 224), dtype=np.float32)
        with torch.inference_mode():
            sample_out = best_core(torch.from_numpy(sample_np)).numpy()
        sig = infer_signature(sample_np, sample_out)
        mlflow.pytorch.log_model(best_core, name="model", signature=sig, input_example=sample_np, registered_model_name=MODEL_NAME)

    versions = [v for v in client.search_model_versions(f"name = '{MODEL_NAME}'") if v.run_id == mlflow_logger.run_id]
    new_ver = str(max(versions, key=lambda v: int(v.version)).version) if versions else "latest"
    if versions:
        client.set_registered_model_alias(MODEL_NAME, "challenger", new_ver)

    candidate_report = {
        "mlflow_run_id": mlflow_logger.run_id,
        "registered_version": new_ver,
        "mode": args.mode,
        "base_version": base_version,
        "base_run_id": base_run_id,
        "gate_passed": gate_passed,
        "train_minutes": train_minutes,
        "sync_info": sync_info,
        "dvc_info": dvc_info,
        "baseline": {"val": base_val_sum, "test": base_test_sum},
        "candidate": {"val": cand_val_sum, "test": cand_test_sum},
        "per_class_test": {
            c: {k: round(float(report_dict[c][k]), 4) for k in ("precision", "recall", "f1-score")}
            for c in class_names
        },
        "pt2_parity_max_diff": max_diff,
        "ood_recalibration": recalibrated_ood,
        "oe_meta": oe_meta,
        "created_at": _utc_now_iso(),
    }
    (models_dir / "candidate_report.json").write_text(json.dumps(candidate_report, indent=2), encoding="utf-8")

    history_path = models_dir / "al_history.json"
    try:
        history_list = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    except Exception:
        history_list = []
    history_list.append({
        "version": f"v{new_ver}",
        "mlflow_run_id": mlflow_logger.run_id,
        "mode": args.mode,
        "new_train": sync_info["new_total"],
        "new_holdout": sync_info.get("holdout_new_total", 0),
        "base_test_acc": base_test_sum["acc"],
        "cand_test_acc": cand_test_sum["acc"],
        "cand_macro_f1": cand_test_sum["macro_f1"],
        "base_pipan_acc": base_pi_acc,
        "cand_pipan_acc": cand_pi_acc,
        "gate_passed": gate_passed,
        "dvc_pushed": dvc_info.get("pushed", False),
        "created_at": candidate_report["created_at"],
    })
    history_path.write_text(json.dumps(history_list[-20:], indent=2), encoding="utf-8")

    write_status(args.status_file, {**status_base, "state": "completed", "phase": "done", "report": candidate_report})
    return candidate_report


def main() -> None:
    parser = argparse.ArgumentParser(description="WasteX Active Learning Replay / Full Retrainer.")
    parser.add_argument("--mode", choices=("replay", "full"), default="replay")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None, help="Samples per epoch for replay sampler")
    parser.add_argument("--pi-share", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "waste_4class_split")
    parser.add_argument("--al-dir", type=Path, default=REPO_ROOT / "data" / "active_learning_labeled")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "artifacts" / "evaluation")
    parser.add_argument("--base-ckpt", type=Path, default=None)
    parser.add_argument("--status-file", type=Path, default=REPO_ROOT / "data" / "pi_captures" / "retrain_status.json")
    parser.add_argument("--dvc-snapshot", action="store_true", help="Snapshot & push datasets via DVC")
    parser.add_argument("--oe-dir", type=Path, default=None, help="Optional non-glass PanOOD directory for Outlier Exposure")
    parser.add_argument("--logitnorm-tau", type=float, default=0.0, help="LogitNorm temperature (e.g. 0.10) for ID cross-entropy")
    parser.add_argument("--oe-weight", type=float, default=0.5, help="Uniform KL Outlier Exposure loss weight")
    parser.add_argument("--energy-weight", type=float, default=0.1, help="Energy hinge loss weight when OE is enabled")
    parser.add_argument("--energy-m-in", type=float, default=-3.5)
    parser.add_argument("--energy-m-out", type=float, default=-1.5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-baseline", action="store_true", help="Also score val_ds during --dry-run")
    args = parser.parse_args()

    try:
        res = run_retraining(args)
        print("RETRAIN_RESULT:", json.dumps(res, indent=2), flush=True)
    except Exception as exc:
        write_status(args.status_file, {"state": "failed", "mode": args.mode, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
