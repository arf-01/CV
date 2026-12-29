"""Minimalist FastAPI backend for WasteX Pi image ingestion, bin fill tracking, and active learning."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLASSES = [
    "food_organics",
    "metal",
    "paper",
    "plastic",
]
DEFAULT_BIN_CAPACITY = 15
NEAR_FULL_RATIO = 0.80


def _load_default_classes() -> list[str]:
    env_classes = os.environ.get("WASTEX_CLASSES", "").strip()
    if env_classes:
        parsed = [c.strip() for c in env_classes.split(",") if c.strip()]
        if parsed:
            return parsed
    cfg_path = REPO_ROOT / "models" / "inference_config.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            classes = data.get("class_names")
            if isinstance(classes, list) and classes:
                return [str(c) for c in classes]
        except Exception:
            pass
    return list(DEFAULT_CLASSES)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_token(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip())
    return cleaned.strip("_") or "unknown"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ReviewRequest(BaseModel):
    reviewed_label: str = Field(..., min_length=1, max_length=64)
    review_status: Literal["approved", "rejected", "pending"] = "approved"
    target_split: Literal["train_ds", "val_ds", "test_ds"] = "train_ds"
    item_group: str | None = Field(default=None, max_length=64)
    notes: str | None = None


class BatchApproveRequest(BaseModel):
    min_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    min_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    limit: int = Field(default=100, ge=1, le=500)


class CapacityUpdateRequest(BaseModel):
    capacity: int = Field(..., ge=1, le=100000)


class ExportRequest(BaseModel):
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    classes: list[str] | None = None


class ApproveModelRequest(BaseModel):
    version: str | None = Field(default=None, max_length=64)
    notes: str | None = None


class OodConfigUpdateRequest(BaseModel):
    enabled: bool = True
    energy_threshold: float | None = None
    min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    min_margin: float = Field(default=0.25, ge=0.0, le=1.0)
    action: Literal["hold_and_notify", "sort_and_flag"] = "hold_and_notify"
    apply_to_approved: bool = True


class RetrainRequest(BaseModel):
    mode: Literal["replay", "full"] = "replay"
    epochs: int | None = Field(default=None, ge=1, le=50)
    force: bool = False
    dvc_snapshot: bool | None = None


class AlSettingsRequest(BaseModel):
    auto_retrain_threshold: int = Field(default=0, ge=0, le=500)
    dvc_snapshot: bool = False


class DeviceHeartbeatRequest(BaseModel):
    device_id: str = Field(default="pi4", min_length=1, max_length=64)
    state: str = Field(..., min_length=1, max_length=48)
    detail: str = Field(default="", max_length=512)
    model_version: str | None = Field(default=None, max_length=64)
    metrics: dict[str, Any] = Field(default_factory=dict)
    last_event: str | None = Field(default=None, max_length=256)


def create_app(
    storage_dir: Path | None = None,
    active_learning_dir: Path | None = None,
    models_dir: Path | None = None,
    class_names: list[str] | None = None,
    default_bin_capacity: int = DEFAULT_BIN_CAPACITY,
) -> FastAPI:
    """Create and configure the minimalist WasteX FastAPI backend."""
    root_dir = Path(
        storage_dir
        or os.environ.get("WASTEX_CAPTURE_DIR")
        or (REPO_ROOT / "data" / "pi_captures")
    ).resolve()
    al_dir = Path(
        active_learning_dir
        or os.environ.get("WASTEX_AL_DIR")
        or (REPO_ROOT / "data" / "active_learning_labeled")
    ).resolve()
    cand_models_dir = Path(
        models_dir
        or os.environ.get("WASTEX_MODELS_DIR")
        or (REPO_ROOT / "models")
    ).resolve()
    approved_models_dir = cand_models_dir / "approved"
    approved_prev_dir = cand_models_dir / "approved_prev"
    dataset_split_dir = Path(
        os.environ.get("WASTEX_DATASET_DIR")
        or (REPO_ROOT / "data" / "waste_4class_split")
    ).resolve()
    images_dir = root_dir / "images"
    db_path = root_dir / "captures.db"
    retrain_status_path = root_dir / "retrain_status.json"
    retrain_log_path = root_dir / "retrain.log"
    al_settings_path = root_dir / "al_settings.json"
    cand_report_path = cand_models_dir / "candidate_report.json"
    al_history_path = cand_models_dir / "al_history.json"
    known_classes = list(class_names or _load_default_classes())
    review_html_path = Path(__file__).resolve().parent / "review.html"

    images_dir.mkdir(parents=True, exist_ok=True)
    al_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def get_db() -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db() -> None:
        with get_db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS captures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    captured_at TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    image_rel_path TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    margin REAL,
                    probabilities_json TEXT,
                    raw_logits_json TEXT,
                    sorted_to_bin INTEGER NOT NULL DEFAULT 1,
                    bin_name TEXT,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    reviewed_label TEXT,
                    target_split TEXT NOT NULL DEFAULT 'train_ds',
                    item_group TEXT,
                    is_ood INTEGER NOT NULL DEFAULT 0,
                    is_uncertain INTEGER NOT NULL DEFAULT 0,
                    ood_score REAL,
                    ood_reason TEXT,
                    notes TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_captures_conf ON captures(confidence);
                CREATE INDEX IF NOT EXISTS idx_captures_status ON captures(review_status);
                CREATE INDEX IF NOT EXISTS idx_captures_class ON captures(predicted_class);

                CREATE TABLE IF NOT EXISTS bin_state (
                    bin_name TEXT PRIMARY KEY,
                    current_count INTEGER NOT NULL DEFAULT 0,
                    capacity INTEGER NOT NULL DEFAULT 50,
                    total_count INTEGER NOT NULL DEFAULT 0,
                    last_item_at TEXT,
                    last_emptied_at TEXT
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'warning',
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    capture_id INTEGER,
                    dedup_key TEXT,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_notif_ack ON notifications(acknowledged, id);
                """
            )
            existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(captures)").fetchall()}
            for col_name, col_def in (
                ("target_split", "TEXT NOT NULL DEFAULT 'train_ds'"),
                ("item_group", "TEXT"),
                ("is_ood", "INTEGER NOT NULL DEFAULT 0"),
                ("is_uncertain", "INTEGER NOT NULL DEFAULT 0"),
                ("ood_score", "REAL"),
                ("ood_reason", "TEXT"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE captures ADD COLUMN {col_name} {col_def}")
            for name in known_classes + ["unknown"]:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO bin_state (bin_name, current_count, capacity, total_count)
                    VALUES (?, 0, ?, 0)
                    """,
                    (name, int(default_bin_capacity)),
                )

    init_db()

    def serialize_bin(row: sqlite3.Row) -> dict[str, Any]:
        cap = max(1, int(row["capacity"]))
        curr = int(row["current_count"])
        ratio = curr / cap
        return {
            "bin_name": row["bin_name"],
            "current_count": curr,
            "capacity": cap,
            "fill_pct": round(min(ratio * 100.0, 999.9), 1),
            "is_near_full": ratio >= NEAR_FULL_RATIO,
            "is_full": ratio >= 1.0,
            "total_count": int(row["total_count"]),
            "last_item_at": row["last_item_at"],
            "last_emptied_at": row["last_emptied_at"],
        }

    def serialize_capture(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "id": row["id"],
            "captured_at": row["captured_at"],
            "received_at": row["received_at"],
            "device_id": row["device_id"],
            "image_rel_path": row["image_rel_path"],
            "image_url": f"/api/captures/{row['id']}/image",
            "predicted_class": row["predicted_class"],
            "confidence": round(float(row["confidence"]), 6),
            "margin": round(float(row["margin"]), 6) if row["margin"] is not None else None,
            "probabilities": json.loads(row["probabilities_json"]) if row["probabilities_json"] else None,
            "raw_logits": json.loads(row["raw_logits_json"]) if row["raw_logits_json"] else None,
            "sorted_to_bin": bool(row["sorted_to_bin"]),
            "bin_name": row["bin_name"],
            "review_status": row["review_status"],
            "reviewed_label": row["reviewed_label"],
            "target_split": row["target_split"] if "target_split" in keys and row["target_split"] else "train_ds",
            "item_group": row["item_group"] if "item_group" in keys else None,
            "is_ood": bool(row["is_ood"]) if "is_ood" in keys else False,
            "is_uncertain": bool(row["is_uncertain"]) if "is_uncertain" in keys else False,
            "ood_score": round(float(row["ood_score"]), 4) if "ood_score" in keys and row["ood_score"] is not None else None,
            "ood_reason": row["ood_reason"] if "ood_reason" in keys else None,
            "notes": row["notes"],
        }

    def _dispatch_webhook_async(payload: dict[str, Any]) -> None:
        webhook_url = os.environ.get("WASTEX_WEBHOOK_URL", "").strip()
        if not webhook_url:
            return
        def _send() -> None:
            try:
                req = urllib.request.Request(
                    webhook_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    resp.read()
            except Exception:
                pass
        threading.Thread(target=_send, name="wastex-webhook", daemon=True).start()

    def _create_notification(
        conn: sqlite3.Connection,
        kind: str,
        severity: str,
        title: str,
        message: str,
        capture_id: int | None = None,
        dedup_key: str | None = None,
    ) -> None:
        if dedup_key:
            exists = conn.execute(
                "SELECT id FROM notifications WHERE dedup_key = ? AND acknowledged = 0 LIMIT 1",
                (dedup_key,),
            ).fetchone()
            if exists is not None:
                return
        now_iso = _utc_now_iso()
        conn.execute(
            """
            INSERT INTO notifications (created_at, kind, severity, title, message, capture_id, dedup_key, acknowledged)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (now_iso, kind, severity, title, message, capture_id, dedup_key),
        )
        _dispatch_webhook_async({
            "kind": kind,
            "severity": severity,
            "title": title,
            "message": message,
            "capture_id": capture_id,
            "created_at": now_iso,
        })

    def _ack_by_dedup_prefix(conn: sqlite3.Connection, keys: tuple[str, ...]) -> None:
        if not keys:
            return
        placeholders = ",".join("?" for _ in keys)
        conn.execute(
            f"UPDATE notifications SET acknowledged = 1 WHERE acknowledged = 0 AND dedup_key IN ({placeholders})",
            keys,
        )

    app = FastAPI(title="WasteX Pi Capture & Fill-Level API", version="1.0.0")
    device_heartbeats: dict[str, dict[str, Any]] = {}
    retrain_state: dict[str, Any] = {"proc": None, "log_handle": None}

    def _read_json_if_exists(path: Path) -> Any:
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _load_al_settings() -> dict[str, Any]:
        saved = _read_json_if_exists(al_settings_path)
        if isinstance(saved, dict):
            return {
                "auto_retrain_threshold": max(0, int(saved.get("auto_retrain_threshold", 0))),
                "dvc_snapshot": bool(saved.get("dvc_snapshot", False)),
            }
        return {"auto_retrain_threshold": 0, "dvc_snapshot": False}

    def _is_retrain_running() -> bool:
        proc = retrain_state.get("proc")
        if proc is not None:
            if proc.poll() is None:
                return True
            fh = retrain_state.get("log_handle")
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
                retrain_state["log_handle"] = None
            retrain_state["proc"] = None
        return False

    def _run_export_approved(
        max_confidence: float | None = None,
        classes: list[str] | None = None,
    ) -> dict[str, Any]:
        clauses = ["review_status = 'approved'", "reviewed_label IS NOT NULL"]
        params: list[Any] = []
        if max_confidence is not None:
            clauses.append("confidence <= ?")
            params.append(float(max_confidence))
        if classes:
            placeholders = ",".join("?" for _ in classes)
            clauses.append(f"reviewed_label IN ({placeholders})")
            params.extend(classes)

        exported_by_class: dict[str, int] = {}
        exported_by_split: dict[str, int] = {"train_ds": 0, "val_ds": 0, "test_ds": 0}
        exported_ids: list[int] = []

        with get_db() as conn:
            rows = conn.execute(
                f"SELECT id, image_rel_path, reviewed_label, target_split, item_group FROM captures WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()

            for row in rows:
                src = images_dir / row["image_rel_path"]
                if not src.is_file():
                    continue
                cls_tok = _safe_token(row["reviewed_label"])
                t_split = (row["target_split"] or "train_ds").strip()
                if t_split not in {"train_ds", "val_ds", "test_ds"}:
                    t_split = "train_ds"
                grp = _safe_token(row["item_group"]) if row["item_group"] else None
                prefix = f"grp_{grp}_" if grp else ""

                if t_split == "train_ds":
                    label_dir = al_dir / cls_tok
                else:
                    label_dir = al_dir / "holdouts" / t_split / cls_tok
                label_dir.mkdir(parents=True, exist_ok=True)
                dst = label_dir / f"{prefix}cap_{row['id']}_{src.name}"
                shutil.copy2(src, dst)
                exported_ids.append(int(row["id"]))
                exported_by_class[row["reviewed_label"]] = exported_by_class.get(row["reviewed_label"], 0) + 1
                exported_by_split[t_split] += 1

            if exported_ids:
                placeholders = ",".join("?" for _ in exported_ids)
                conn.execute(
                    f"UPDATE captures SET review_status = 'exported' WHERE id IN ({placeholders})",
                    exported_ids,
                )

        return {
            "exported_total": len(exported_ids),
            "exported_by_class": exported_by_class,
            "exported_by_split": exported_by_split,
            "destination_dir": str(al_dir),
        }

    def _compute_al_summary() -> dict[str, Any]:
        with get_db() as conn:
            status_rows = conn.execute(
                "SELECT review_status, COUNT(*) AS cnt FROM captures GROUP BY review_status"
            ).fetchall()
        counts_by_status = {st: 0 for st in ("pending", "approved", "rejected", "exported")}
        for r in status_rows:
            counts_by_status[str(r["review_status"])] = int(r["cnt"])

        existing_pi_stems: set[str] = set()
        train_pi_counts: dict[str, int] = {}
        for cls in known_classes:
            train_cls_dir = dataset_split_dir / "train_ds" / cls
            train_pi = list(train_cls_dir.glob("pi_*")) if train_cls_dir.is_dir() else []
            train_pi_counts[cls] = len(train_pi)
            for split in ("train_ds", "val_ds", "test_ds"):
                sp_dir = dataset_split_dir / split / cls
                if sp_dir.is_dir():
                    for p in sp_dir.glob("pi_*"):
                        existing_pi_stems.add(f"{cls}/{p.stem}")

        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        al_counts: dict[str, int] = {}
        unsynced_counts: dict[str, int] = {}
        unsynced_holdout_total = 0
        for cls in known_classes:
            cdir = al_dir / cls
            imgs = (
                [p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in img_exts]
                if cdir.is_dir() else []
            )
            al_counts[cls] = len(imgs)
            unsynced_counts[cls] = sum(1 for p in imgs if f"{cls}/pi_{p.stem}" not in existing_pi_stems)
            for h_split in ("val_ds", "test_ds"):
                hdir = al_dir / "holdouts" / h_split / cls
                if hdir.is_dir():
                    unsynced_holdout_total += sum(
                        1 for p in hdir.iterdir()
                        if p.is_file() and p.suffix.lower() in img_exts and f"{cls}/pi_{p.stem}" not in existing_pi_stems
                    )

        unsynced_total = sum(unsynced_counts.values()) + unsynced_holdout_total
        ready_new_total = unsynced_total + counts_by_status["approved"]
        settings = _load_al_settings()
        return {
            "counts_by_status": counts_by_status,
            "al_dir_counts": al_counts,
            "train_pi_counts": train_pi_counts,
            "unsynced_al_counts": unsynced_counts,
            "unsynced_holdout_total": unsynced_holdout_total,
            "unsynced_al_total": unsynced_total,
            "ready_new_total": ready_new_total,
            "min_recommended": 8,
            "retrain_running": _is_retrain_running(),
            "settings": settings,
        }

    def _launch_retrain_process(
        mode: str = "replay",
        epochs: int | None = None,
        force: bool = False,
        dvc_snapshot: bool | None = None,
    ) -> dict[str, Any]:
        if _is_retrain_running():
            raise HTTPException(status_code=409, detail="Retraining job is already running.")

        script_path = REPO_ROOT / "scripts" / "retrain_al.py"
        if not script_path.is_file():
            raise HTTPException(status_code=500, detail=f"Retrain script missing: {script_path}")

        export_res = _run_export_approved()
        summary = _compute_al_summary()
        if summary["unsynced_al_total"] == 0 and not force:
            raise HTTPException(
                status_code=400,
                detail="No new approved/unsynced Active Learning captures found. Approve captures first or enable force retrain.",
            )

        use_dvc = summary["settings"]["dvc_snapshot"] if dvc_snapshot is None else bool(dvc_snapshot)
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--mode",
            mode,
            "--dataset",
            str(dataset_split_dir),
            "--al-dir",
            str(al_dir),
            "--models-dir",
            str(cand_models_dir),
            "--status-file",
            str(retrain_status_path),
        ]
        if epochs is not None:
            cmd.extend(["--epochs", str(epochs)])
        if use_dvc:
            cmd.append("--dvc-snapshot")

        retrain_status_path.parent.mkdir(parents=True, exist_ok=True)
        retrain_status_path.write_text(
            json.dumps({"state": "running", "phase": "launching", "mode": mode, "started_at": _utc_now_iso()}, indent=2),
            encoding="utf-8",
        )
        log_fh = retrain_log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        retrain_state["proc"] = proc
        retrain_state["log_handle"] = log_fh
        return {
            "started": True,
            "pid": proc.pid,
            "mode": mode,
            "dvc_snapshot": use_dvc,
            "exported_now": export_res["exported_total"],
            "unsynced_al_total": summary["unsynced_al_total"],
        }

    def _model_status_payload() -> dict[str, Any]:
        cand_pt2 = cand_models_dir / "model.pt2"
        cand_cfg_p = cand_models_dir / "inference_config.json"
        cand_cfg = {}
        if cand_cfg_p.is_file():
            try:
                cand_cfg = json.loads(cand_cfg_p.read_text(encoding="utf-8"))
            except Exception:
                cand_cfg = {}
        cand_sha = _file_sha256(cand_pt2) if cand_pt2.is_file() else None
        cand_info = {
            "exists": cand_pt2.is_file(),
            "sha256": cand_sha,
            "size_mb": round(cand_pt2.stat().st_size / (1024 * 1024), 3) if cand_pt2.is_file() else None,
            "mlflow_run_id": cand_cfg.get("mlflow_run_id"),
            "class_names": cand_cfg.get("class_names"),
            "output_type": cand_cfg.get("output_type"),
            "ood": cand_cfg.get("ood"),
        }

        manifest_p = approved_models_dir / "manifest.json"
        app_pt2 = approved_models_dir / "model.pt2"
        app_cfg = _read_json_if_exists(approved_models_dir / "inference_config.json") or {}
        if manifest_p.is_file() and app_pt2.is_file():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            app_info = {
                "approved": True,
                **manifest,
                "is_up_to_date": bool(cand_sha and cand_sha == manifest.get("sha256")),
                "ood": app_cfg.get("ood"),
            }
        else:
            app_info = {"approved": False, "is_up_to_date": False, "ood": None}
        prev_manifest = _read_json_if_exists(approved_prev_dir / "manifest.json")
        hist = _read_json_if_exists(al_history_path)
        return {
            "candidate": cand_info,
            "approved": app_info,
            "has_rollback": bool(prev_manifest and (approved_prev_dir / "model.pt2").is_file()),
            "rollback_version": prev_manifest.get("version") if isinstance(prev_manifest, dict) else None,
            "candidate_report": _read_json_if_exists(cand_report_path),
            "al_history": hist if isinstance(hist, list) else [],
        }

    @app.get("/", response_class=HTMLResponse)
    @app.get("/review", response_class=HTMLResponse)
    def review_ui() -> HTMLResponse:
        if not review_html_path.is_file():
            raise HTTPException(status_code=404, detail="Review UI template missing.")
        return HTMLResponse(content=review_html_path.read_text(encoding="utf-8"))

    @app.get("/api/model/status")
    def get_model_status() -> dict[str, Any]:
        return _model_status_payload()

    @app.put("/api/model/ood")
    def update_ood_config(req: OodConfigUpdateRequest) -> dict[str, Any]:
        def _patch_cfg(cfg_p: Path) -> None:
            if not cfg_p.is_file():
                return
            data = json.loads(cfg_p.read_text(encoding="utf-8"))
            prev_ood = data.get("ood") if isinstance(data.get("ood"), dict) else {}
            ood_block = {
                "enabled": bool(req.enabled),
                "mode": str(prev_ood.get("mode", "energy+margin")),
                "tpr_target": float(prev_ood.get("tpr_target", 0.97)),
                "temperature": float(prev_ood.get("temperature", 1.0)),
                "energy_threshold": req.energy_threshold if req.energy_threshold is not None else prev_ood.get("energy_threshold"),
                "min_confidence": float(req.min_confidence),
                "min_margin": float(req.min_margin),
                "action": req.action,
                "uncertain_action": str(prev_ood.get("uncertain_action", "hold_and_notify")),
                "calibrated_at": _utc_now_iso(),
            }
            if prev_ood.get("model_sha256"):
                ood_block["model_sha256"] = prev_ood["model_sha256"]
            data["ood_enabled"] = bool(req.enabled)
            data["ood"] = ood_block
            cfg_p.write_text(json.dumps(data, indent=2), encoding="utf-8")

        _patch_cfg(cand_models_dir / "inference_config.json")
        if req.apply_to_approved:
            _patch_cfg(approved_models_dir / "inference_config.json")
        return _model_status_payload()

    @app.post("/api/model/approve")
    def approve_model(req: ApproveModelRequest | None = None) -> dict[str, Any]:
        req = req or ApproveModelRequest()
        cand_pt2 = cand_models_dir / "model.pt2"
        cand_cfg_p = cand_models_dir / "inference_config.json"
        if not cand_pt2.is_file() or not cand_cfg_p.is_file():
            raise HTTPException(status_code=404, detail="Candidate models/model.pt2 or inference_config.json missing.")

        cand_cfg = json.loads(cand_cfg_p.read_text(encoding="utf-8"))
        sha256 = _file_sha256(cand_pt2)
        version = (req.version or datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")).strip()

        if (approved_models_dir / "model.pt2").is_file() and (approved_models_dir / "manifest.json").is_file():
            old_manifest = _read_json_if_exists(approved_models_dir / "manifest.json") or {}
            if old_manifest.get("sha256") != sha256:
                approved_prev_dir.mkdir(parents=True, exist_ok=True)
                for fn in ("model.pt2", "inference_config.json", "manifest.json"):
                    src_p = approved_models_dir / fn
                    if src_p.is_file():
                        shutil.copy2(src_p, approved_prev_dir / fn)

        approved_models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_pt2, approved_models_dir / "model.pt2")
        shutil.copy2(cand_cfg_p, approved_models_dir / "inference_config.json")
        manifest = {
            "version": version,
            "sha256": sha256,
            "size_bytes": cand_pt2.stat().st_size,
            "approved_at": _utc_now_iso(),
            "mlflow_run_id": cand_cfg.get("mlflow_run_id"),
            "class_names": cand_cfg.get("class_names", known_classes),
            "output_type": cand_cfg.get("output_type", "raw_logits"),
            "notes": req.notes,
        }
        (approved_models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return _model_status_payload()

    @app.post("/api/model/rollback")
    def rollback_model() -> dict[str, Any]:
        if not (approved_prev_dir / "model.pt2").is_file() or not (approved_prev_dir / "manifest.json").is_file():
            raise HTTPException(status_code=404, detail="No previous approved model snapshot available for rollback.")

        tmp_swap = cand_models_dir / "_swap_approved_tmp"
        if tmp_swap.exists():
            shutil.rmtree(tmp_swap)
        if approved_models_dir.exists():
            shutil.move(str(approved_models_dir), str(tmp_swap))
        shutil.move(str(approved_prev_dir), str(approved_models_dir))
        if tmp_swap.exists():
            shutil.move(str(tmp_swap), str(approved_prev_dir))
        return _model_status_payload()

    @app.get("/api/model/latest")
    def get_latest_approved_model() -> dict[str, Any]:
        manifest_p = approved_models_dir / "manifest.json"
        app_pt2 = approved_models_dir / "model.pt2"
        app_cfg_p = approved_models_dir / "inference_config.json"
        if not manifest_p.is_file() or not app_pt2.is_file() or not app_cfg_p.is_file():
            return {"approved": False, "reason": "No approved model published yet."}
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        cfg_data = json.loads(app_cfg_p.read_text(encoding="utf-8"))
        return {
            "approved": True,
            **manifest,
            "inference_config": cfg_data,
            "download_url": "/api/model/latest/download",
        }

    @app.get("/api/model/latest/download")
    def download_latest_approved_model() -> FileResponse:
        app_pt2 = approved_models_dir / "model.pt2"
        if not (approved_models_dir / "manifest.json").is_file() or not app_pt2.is_file():
            raise HTTPException(status_code=404, detail="No approved model available for download.")
        return FileResponse(app_pt2, media_type="application/octet-stream", filename="model.pt2")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        with get_db() as conn:
            total = conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
            pending = conn.execute("SELECT COUNT(*) FROM captures WHERE review_status = 'pending'").fetchone()[0]
        return {
            "status": "ok",
            "classes": known_classes,
            "total_captures": int(total),
            "pending_review": int(pending),
            "storage_dir": str(root_dir),
        }

    @app.post("/api/device/heartbeat")
    def post_device_heartbeat(req: DeviceHeartbeatRequest) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        now_ts = now.timestamp()
        prev = device_heartbeats.get(req.device_id)
        same_state = prev is not None and prev.get("state") == req.state
        state_since_ts = float(prev["state_since_ts"]) if (same_state and "state_since_ts" in prev) else now_ts

        entry = {
            "device_id": req.device_id,
            "state": req.state,
            "detail": req.detail,
            "model_version": req.model_version,
            "metrics": req.metrics,
            "last_event": req.last_event,
            "updated_at": now.isoformat(timespec="seconds"),
            "state_since_ts": state_since_ts,
            "_ts": now_ts,
        }
        device_heartbeats[req.device_id] = entry

        with get_db() as conn:
            if req.state == "OOD_HOLD":
                _create_notification(
                    conn,
                    kind="ood_hold",
                    severity="critical",
                    title="Unknown Object on Pan (Servos Held)",
                    message=req.detail or f"{req.device_id} detected an unfamiliar OOD object; please remove it from the pan.",
                    dedup_key=f"ood_hold:{req.device_id}",
                )
            elif req.state == "UNCERTAIN_HOLD":
                _create_notification(
                    conn,
                    kind="uncertain_hold",
                    severity="critical",
                    title="Uncertain Item on Pan (Servos Held)",
                    message=req.detail or f"{req.device_id} detected a low-confidence/margin item; please remove it from the pan.",
                    dedup_key=f"uncertain_hold:{req.device_id}",
                )
            elif req.state == "WAIT_CLEAR" and (now_ts - state_since_ts) >= 30.0:
                _create_notification(
                    conn,
                    kind="pi_stuck",
                    severity="warning",
                    title="Pi Waiting in WAIT_CLEAR (>30s)",
                    message=f"{req.device_id} has been waiting for pan reset for {int(now_ts - state_since_ts)}s ({req.detail}).",
                    dedup_key=f"pi_stuck:{req.device_id}",
                )
            elif req.state == "IDLE_READY":
                _ack_by_dedup_prefix(conn, (f"ood_hold:{req.device_id}", f"uncertain_hold:{req.device_id}", f"pi_stuck:{req.device_id}"))

        return {"ok": True}

    @app.get("/api/notifications")
    def list_notifications(only_unread: bool = Query(default=False)) -> dict[str, Any]:
        where_sql = "WHERE acknowledged = 0" if only_unread else ""
        with get_db() as conn:
            unread = conn.execute("SELECT COUNT(*) FROM notifications WHERE acknowledged = 0").fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM notifications {where_sql} ORDER BY acknowledged ASC, id DESC LIMIT 30"
            ).fetchall()
        return {
            "unread_count": int(unread),
            "items": [dict(r) for r in rows],
        }

    @app.post("/api/notifications/{notif_id}/ack")
    def ack_notification(notif_id: int) -> dict[str, Any]:
        with get_db() as conn:
            row = conn.execute("SELECT id FROM notifications WHERE id = ?", (notif_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Notification not found.")
            conn.execute("UPDATE notifications SET acknowledged = 1 WHERE id = ?", (notif_id,))
        return {"acknowledged": notif_id}

    @app.post("/api/notifications/ack-all")
    def ack_all_notifications() -> dict[str, Any]:
        with get_db() as conn:
            cur = conn.execute("UPDATE notifications SET acknowledged = 1 WHERE acknowledged = 0")
        return {"acknowledged_count": int(cur.rowcount)}

    @app.get("/api/device/status")
    def get_device_status() -> dict[str, Any]:
        now_ts = datetime.now(timezone.utc).timestamp()
        devices = []
        for dev_id in sorted(device_heartbeats.keys()):
            d = device_heartbeats[dev_id]
            age_s = round(max(0.0, now_ts - float(d["_ts"])), 1)
            is_stopped = d["state"] in {"OFFLINE", "STOPPED"}
            online = (not is_stopped) and (age_s <= 8.0)
            devices.append({
                "device_id": dev_id,
                "state": d["state"],
                "detail": d["detail"],
                "model_version": d["model_version"],
                "metrics": d["metrics"],
                "last_event": d["last_event"],
                "updated_at": d["updated_at"],
                "age_seconds": age_s,
                "online": online,
            })
        return {"devices": devices}

    @app.post("/api/captures", status_code=201)
    async def upload_capture(
        image: UploadFile = File(...),
        predicted_class: str = Form(...),
        confidence: float = Form(..., ge=0.0, le=1.0),
        margin: float | None = Form(None),
        probabilities_json: str | None = Form(None),
        raw_logits_json: str | None = Form(None),
        device_id: str = Form("pi4"),
        captured_at: str | None = Form(None),
        sorted_to_bin: bool = Form(True),
        bin_name: str | None = Form(None),
        is_ood: bool = Form(False),
        is_uncertain: bool = Form(False),
        ood_score: float | None = Form(None),
        ood_reason: str | None = Form(None),
    ) -> dict[str, Any]:
        payload = await image.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

        ext = Path(image.filename or "capture.jpg").suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            ext = ".jpg"

        now_iso = _utc_now_iso()
        cap_time = captured_at or now_iso
        day_folder = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        safe_cls = _safe_token(predicted_class)
        fname = f"{datetime.now(timezone.utc).strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}_{safe_cls}_{int(round(confidence * 100)):02d}{ext}"
        rel_path = Path(day_folder) / fname
        abs_path = images_dir / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(payload)

        for field_name, raw_json in (("probabilities_json", probabilities_json), ("raw_logits_json", raw_logits_json)):
            if raw_json:
                try:
                    json.loads(raw_json)
                except json.JSONDecodeError as exc:
                    abs_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=422, detail=f"Invalid JSON in {field_name}: {exc}") from exc

        target_bin = (bin_name or predicted_class).strip() if sorted_to_bin else None

        with get_db() as conn:
            cur = conn.execute(
                """
                INSERT INTO captures (
                    captured_at, received_at, device_id, image_rel_path,
                    predicted_class, confidence, margin, probabilities_json,
                    raw_logits_json, sorted_to_bin, bin_name,
                    is_ood, is_uncertain, ood_score, ood_reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cap_time,
                    now_iso,
                    device_id.strip() or "pi4",
                    rel_path.as_posix(),
                    predicted_class.strip(),
                    float(confidence),
                    float(margin) if margin is not None else None,
                    probabilities_json,
                    raw_logits_json,
                    1 if sorted_to_bin else 0,
                    target_bin,
                    1 if is_ood else 0,
                    1 if is_uncertain else 0,
                    float(ood_score) if ood_score is not None else None,
                    ood_reason,
                ),
            )
            capture_id = int(cur.lastrowid)
            capture_row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()

            if is_ood:
                score_txt = f"{ood_score:.2f}" if ood_score is not None else "n/a"
                _create_notification(
                    conn,
                    kind="ood",
                    severity="critical",
                    title="OOD / Unknown Item Captured",
                    message=f"Capture #{capture_id} flagged OOD (E={score_txt}, top1={predicted_class} {confidence*100:.0f}%).",
                    capture_id=capture_id,
                )
            elif is_uncertain:
                marg_txt = f"{margin*100:.0f}%" if margin is not None else "n/a"
                _create_notification(
                    conn,
                    kind="uncertain",
                    severity="warning",
                    title="Uncertain Item Held on Pan (Remove Manually)",
                    message=f"Capture #{capture_id} held ({predicted_class} {confidence*100:.0f}%, margin={marg_txt}). Remove item and review.",
                    capture_id=capture_id,
                )

            bin_info = None
            if target_bin:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO bin_state (bin_name, current_count, capacity, total_count)
                    VALUES (?, 0, ?, 0)
                    """,
                    (target_bin, int(default_bin_capacity)),
                )
                conn.execute(
                    """
                    UPDATE bin_state
                    SET current_count = current_count + 1,
                        total_count = total_count + 1,
                        last_item_at = ?
                    WHERE bin_name = ?
                    """,
                    (cap_time, target_bin),
                )
                bin_row = conn.execute("SELECT * FROM bin_state WHERE bin_name = ?", (target_bin,)).fetchone()
                bin_info = serialize_bin(bin_row)
                if bin_info["is_full"]:
                    _create_notification(
                        conn,
                        kind="bin_full",
                        severity="critical",
                        title=f"Bin Full: {target_bin}",
                        message=f"Bin '{target_bin}' reached {bin_info['current_count']}/{bin_info['capacity']}. Empty bin now.",
                        dedup_key=f"bin_full:{target_bin}",
                    )
                elif bin_info["is_near_full"]:
                    _create_notification(
                        conn,
                        kind="bin_near_full",
                        severity="warning",
                        title=f"Bin Near Full: {target_bin}",
                        message=f"Bin '{target_bin}' is at {bin_info['fill_pct']}% ({bin_info['current_count']}/{bin_info['capacity']}).",
                        dedup_key=f"bin_near_full:{target_bin}",
                    )

        return {"capture": serialize_capture(capture_row), "bin": bin_info}

    @app.get("/api/captures")
    def list_captures(
        min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
        max_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
        predicted_class: str | None = Query(default=None),
        review_status: Literal["pending", "approved", "rejected", "exported"] | None = Query(default=None),
        only_ood: bool = Query(default=False),
        only_uncertain: bool = Query(default=False),
        order: Literal["newest", "lowest_confidence"] = Query(default="newest"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(float(min_confidence))
        if max_confidence is not None:
            clauses.append("confidence <= ?")
            params.append(float(max_confidence))
        if predicted_class is not None:
            clauses.append("predicted_class = ?")
            params.append(predicted_class)
        if review_status is not None:
            clauses.append("review_status = ?")
            params.append(review_status)
        if only_ood:
            clauses.append("is_ood = 1")
        if only_uncertain:
            clauses.append("(is_ood = 1 OR is_uncertain = 1)")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = "ORDER BY confidence ASC, id DESC" if order == "lowest_confidence" else "ORDER BY id DESC"

        with get_db() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM captures {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM captures {where_sql} {order_sql} LIMIT ? OFFSET ?",
                params + [int(limit), int(offset)],
            ).fetchall()
        return {"total": int(total), "items": [serialize_capture(r) for r in rows]}

    @app.get("/api/captures/{capture_id}/image")
    def get_capture_image(capture_id: int) -> FileResponse:
        with get_db() as conn:
            row = conn.execute("SELECT image_rel_path FROM captures WHERE id = ?", (capture_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Capture not found.")
        img_path = images_dir / row["image_rel_path"]
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Stored image file is missing.")
        return FileResponse(img_path)

    @app.patch("/api/captures/{capture_id}/review")
    def review_capture(capture_id: int, req: ReviewRequest) -> dict[str, Any]:
        clean_label = req.reviewed_label.strip()
        if req.review_status == "approved" and clean_label not in known_classes:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot approve label '{clean_label}' into 4-class training ({', '.join(known_classes)}). Reject OOD/unknown captures instead.",
            )
        with get_db() as conn:
            row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Capture not found.")
            conn.execute(
                """
                UPDATE captures
                SET reviewed_label = ?, review_status = ?, target_split = ?, item_group = ?, notes = ?
                WHERE id = ?
                """,
                (
                    clean_label,
                    req.review_status,
                    req.target_split,
                    req.item_group.strip() if req.item_group else None,
                    req.notes,
                    capture_id,
                ),
            )
            if req.review_status in {"approved", "rejected"}:
                conn.execute(
                    "UPDATE notifications SET acknowledged = 1 WHERE acknowledged = 0 AND capture_id = ?",
                    (capture_id,),
                )
            updated = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
        return serialize_capture(updated)

    @app.post("/api/captures/batch-approve")
    def batch_approve_captures(req: BatchApproveRequest | None = None) -> dict[str, Any]:
        req = req or BatchApproveRequest()
        placeholders = ",".join("?" for _ in known_classes)
        clauses = [
            "review_status = 'pending'",
            "is_ood = 0",
            "is_uncertain = 0",
            f"predicted_class IN ({placeholders})",
            "confidence >= ?",
        ]
        params: list[Any] = [*known_classes, float(req.min_confidence)]
        if req.min_margin is not None:
            clauses.append("(margin IS NOT NULL AND margin >= ?)")
            params.append(float(req.min_margin))

        with get_db() as conn:
            rows = conn.execute(
                f"SELECT id, predicted_class FROM captures WHERE {' AND '.join(clauses)} ORDER BY confidence DESC LIMIT ?",
                params + [int(req.limit)],
            ).fetchall()
            for r in rows:
                conn.execute(
                    """
                    UPDATE captures
                    SET reviewed_label = ?, review_status = 'approved', target_split = 'train_ds'
                    WHERE id = ?
                    """,
                    (r["predicted_class"], int(r["id"])),
                )
        return {"approved_count": len(rows)}

    @app.delete("/api/captures/{capture_id}")
    def delete_capture(capture_id: int) -> dict[str, Any]:
        with get_db() as conn:
            row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Capture not found.")
            (images_dir / row["image_rel_path"]).unlink(missing_ok=True)
            conn.execute("DELETE FROM captures WHERE id = ?", (capture_id,))
            if row["sorted_to_bin"] and row["bin_name"]:
                conn.execute(
                    """
                    UPDATE bin_state
                    SET current_count = MAX(0, current_count - 1),
                        total_count = MAX(0, total_count - 1)
                    WHERE bin_name = ?
                    """,
                    (row["bin_name"],),
                )
        return {"deleted": capture_id}

    @app.post("/api/active-learning/export")
    def export_active_learning(req: ExportRequest | None = None) -> dict[str, Any]:
        req = req or ExportRequest()
        res = _run_export_approved(max_confidence=req.max_confidence, classes=req.classes)
        summary = _compute_al_summary()
        thresh = int(summary["settings"]["auto_retrain_threshold"])
        auto_triggered = None
        if thresh > 0 and summary["unsynced_al_total"] >= thresh and not _is_retrain_running():
            auto_triggered = _launch_retrain_process(mode="replay", dvc_snapshot=summary["settings"]["dvc_snapshot"])
        return {**res, "auto_triggered": auto_triggered}

    @app.get("/api/active-learning/summary")
    def active_learning_summary() -> dict[str, Any]:
        return _compute_al_summary()

    @app.put("/api/active-learning/settings")
    def update_al_settings(req: AlSettingsRequest) -> dict[str, Any]:
        data = {
            "auto_retrain_threshold": int(req.auto_retrain_threshold),
            "dvc_snapshot": bool(req.dvc_snapshot),
        }
        al_settings_path.parent.mkdir(parents=True, exist_ok=True)
        al_settings_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    @app.get("/api/active-learning/retrain/status")
    def active_learning_retrain_status() -> dict[str, Any]:
        running = _is_retrain_running()
        status_data = _read_json_if_exists(retrain_status_path) or {"state": "idle"}
        if running and status_data.get("state") != "running":
            status_data = {**status_data, "state": "running"}
        elif not running and status_data.get("state") == "running":
            status_data = {**status_data, "state": "stopped"}

        log_tail = ""
        if retrain_log_path.is_file():
            try:
                lines = retrain_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                log_tail = "\n".join(lines[-25:])
            except Exception:
                log_tail = ""

        return {
            "is_running": running,
            "status": status_data,
            "log_tail": log_tail,
            "candidate_report": _read_json_if_exists(cand_report_path),
        }

    @app.post("/api/active-learning/retrain")
    def start_active_learning_retrain(req: RetrainRequest | None = None) -> dict[str, Any]:
        req = req or RetrainRequest()
        return _launch_retrain_process(
            mode=req.mode,
            epochs=req.epochs,
            force=req.force,
            dvc_snapshot=req.dvc_snapshot,
        )

    @app.get("/api/bins")
    def list_bins() -> dict[str, Any]:
        allowed_bins = set(known_classes) | {"unknown"}
        with get_db() as conn:
            rows = conn.execute("SELECT * FROM bin_state ORDER BY bin_name ASC").fetchall()
        bins = [serialize_bin(r) for r in rows if r["bin_name"] in allowed_bins]
        alerts = [b["bin_name"] for b in bins if b["is_near_full"]]
        return {"bins": bins, "alerts": alerts}

    @app.post("/api/bins/{bin_name}/empty")
    def empty_bin(bin_name: str) -> dict[str, Any]:
        now_iso = _utc_now_iso()
        with get_db() as conn:
            row = conn.execute("SELECT * FROM bin_state WHERE bin_name = ?", (bin_name,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"Unknown bin: {bin_name}")
            conn.execute(
                "UPDATE bin_state SET current_count = 0, last_emptied_at = ? WHERE bin_name = ?",
                (now_iso, bin_name),
            )
            _ack_by_dedup_prefix(conn, (f"bin_near_full:{bin_name}", f"bin_full:{bin_name}"))
            updated = conn.execute("SELECT * FROM bin_state WHERE bin_name = ?", (bin_name,)).fetchone()
        return serialize_bin(updated)

    @app.patch("/api/bins/{bin_name}/capacity")
    def update_bin_capacity(bin_name: str, req: CapacityUpdateRequest) -> dict[str, Any]:
        with get_db() as conn:
            row = conn.execute("SELECT * FROM bin_state WHERE bin_name = ?", (bin_name,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"Unknown bin: {bin_name}")
            conn.execute("UPDATE bin_state SET capacity = ? WHERE bin_name = ?", (req.capacity, bin_name))
            updated = conn.execute("SELECT * FROM bin_state WHERE bin_name = ?", (bin_name,)).fetchone()
        return serialize_bin(updated)

    return app


app = create_app()
