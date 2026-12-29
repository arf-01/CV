"""Minimalist Raspberry Pi capture, local raw-logit inference, and PC upload client."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sort_trash import (  # noqa: E402
    DEFAULT_CFG_PATH,
    actuate_bin,
    build_preprocess,
    capture_empty_baseline,
    center_all_servos,
    diff_ratio,
    evaluate_pan_presence,
    extract_pan_features,
    grab_pan_crop,
    load_empty_reference,
    open_camera,
    set_pin_pulldown,
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_local_model_version(cfg: dict) -> str | None:
    """Read local version or short run ID from inference_config.json if available."""
    try:
        model_path = Path(cfg["model"]["path"])
        cfg_p = model_path.parent / "inference_config.json"
        if cfg_p.is_file():
            data = json.loads(cfg_p.read_text(encoding="utf-8"))
            if data.get("version"):
                return str(data["version"])
            if data.get("mlflow_run_id"):
                return str(data["mlflow_run_id"])[:8]
        if model_path.is_file():
            return _file_sha256(model_path)[:8]
    except Exception:
        pass
    return None


class StatusReporter:
    """Non-blocking background heartbeat sender so status updates never stall camera/servo loops."""

    def __init__(self, api_url: str, device_id: str, model_version: str | None = None, min_interval_s: float = 1.5) -> None:
        self.url = f"{api_url.rstrip('/')}/api/device/heartbeat"
        self.device_id = device_id
        self.model_version = model_version
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: dict | None = None
        self._last_state: str | None = None
        self._last_sent_at = 0.0
        self._last_event: str | None = None
        self._thread = threading.Thread(target=self._run, name="pi-status-reporter", daemon=True)
        self._thread.start()

    def set_model_version(self, version: str | None) -> None:
        with self._lock:
            self.model_version = version

    def set_api_url(self, api_url: str) -> None:
        new_url = f"{api_url.rstrip('/')}/api/device/heartbeat"
        with self._lock:
            if self.url != new_url:
                self.url = new_url
                self._last_state = None

    def report(
        self,
        state: str,
        detail: str = "",
        metrics: dict | None = None,
        last_event: str | None = None,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            if last_event is not None:
                self._last_event = last_event
            state_changed = (state != self._last_state) or (last_event is not None)
            if not force and not state_changed and (now - self._last_sent_at) < self.min_interval_s:
                return
            self._last_state = state
            self._last_sent_at = now
            self._pending = {
                "device_id": self.device_id,
                "state": state,
                "detail": detail,
                "model_version": self.model_version,
                "metrics": metrics or {},
                "last_event": self._last_event,
            }
            self._event.set()

    def _post(self, payload: dict) -> None:
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                resp.read()
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop:
            self._event.wait(timeout=1.0)
            self._event.clear()
            while True:
                with self._lock:
                    payload = self._pending
                    self._pending = None
                if payload is None:
                    break
                self._post(payload)

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)
        with self._lock:
            mv = self.model_version
            le = self._last_event
        self._post(
            {
                "device_id": self.device_id,
                "state": "STOPPED",
                "detail": "Capture process exited cleanly.",
                "model_version": mv,
                "metrics": {},
                "last_event": le,
            }
        )


def _check_wastex_health(api_url: str, timeout_s: float = 1.0) -> bool:
    """Return True if api_url responds as a live WasteX FastAPI backend."""
    try:
        with urllib.request.urlopen(f"{api_url.rstrip('/')}/api/health", timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return isinstance(data, dict) and data.get("status") == "ok" and "classes" in data
    except Exception:
        return False


def _local_ipv4_prefixes() -> list[str]:
    """Return /24 prefixes (e.g. '172.21.213') for active local non-loopback IPv4 interfaces."""
    candidates: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
                candidates.append(ip)
    except Exception:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip and not ip.startswith(("127.", "169.254.")):
                candidates.append(ip)
    except Exception:
        pass
    prefixes: list[str] = []
    for ip in candidates:
        parts = ip.split(".")
        if len(parts) == 4:
            pref = ".".join(parts[:3])
            if pref not in prefixes:
                prefixes.append(pref)
    return prefixes


def discover_pc_api_url(
    current_url: str,
    cfg: dict | None = None,
    config_path: Path | None = None,
    prefixes: list[str] | None = None,
) -> str:
    """Verify current_url or auto-discover the PC FastAPI server on the active /24 subnet."""
    base = current_url.rstrip("/")
    if _check_wastex_health(base, timeout_s=1.5):
        return base

    parsed = urllib.parse.urlparse(base)
    port = parsed.port or 8000
    scan_prefixes = prefixes if prefixes is not None else _local_ipv4_prefixes()
    if not scan_prefixes:
        return base

    last_octet = None
    if parsed.hostname:
        host_parts = parsed.hostname.split(".")
        if len(host_parts) == 4 and host_parts[-1].isdigit():
            last_octet = int(host_parts[-1])

    candidates: list[str] = []
    for pref in scan_prefixes:
        if last_octet is not None:
            quick = f"http://{pref}.{last_octet}:{port}"
            if _check_wastex_health(quick, timeout_s=0.5):
                print(f"[NET] Auto-discovered PC API at {quick} (was {base})", flush=True)
                if cfg is not None:
                    cfg.setdefault("pc_api", {})["url"] = quick
                    if config_path is not None and config_path.is_file():
                        config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                return quick
        for i in range(1, 255):
            if last_octet is not None and i == last_octet:
                continue
            candidates.append(f"http://{pref}.{i}:{port}")

    def _probe(url: str) -> str | None:
        return url if _check_wastex_health(url, timeout_s=0.35) else None

    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
        for hit in ex.map(_probe, candidates):
            if hit:
                print(f"[NET] Auto-discovered PC API at {hit} (was {base})", flush=True)
                if cfg is not None:
                    cfg.setdefault("pc_api", {})["url"] = hit
                    if config_path is not None and config_path.is_file():
                        config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                return hit
    return base


def _apply_remote_inference_config(
    manifest: dict,
    model_path: Path,
    cfg: dict,
    config_path: Path | None = None,
) -> bool:
    """Sync remote inference_config.json (including OOD thresholds) into local cfg & files."""
    inf_cfg = dict(manifest.get("inference_config") or {})
    if manifest.get("version"):
        inf_cfg["version"] = manifest["version"]
    if not inf_cfg:
        return False

    local_cfg_path = model_path.parent / "inference_config.json"
    prev_text = local_cfg_path.read_text(encoding="utf-8") if local_cfg_path.is_file() else ""
    new_text = json.dumps(inf_cfg, indent=2)
    remote_ood = inf_cfg.get("ood") if isinstance(inf_cfg.get("ood"), dict) else None
    ood_changed = remote_ood is not None and cfg.get("model", {}).get("ood") != remote_ood
    if prev_text == new_text and not ood_changed:
        return False

    local_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    local_cfg_path.write_text(new_text, encoding="utf-8")
    if inf_cfg.get("class_names"):
        cfg["model"]["classes"] = list(inf_cfg["class_names"])
    if isinstance(inf_cfg.get("input_size"), list) and inf_cfg["input_size"]:
        cfg["model"]["input_size"] = int(inf_cfg["input_size"][0])
    norm = inf_cfg.get("normalization") or {}
    if norm.get("mean") and norm.get("std"):
        cfg["model"]["mean"] = list(norm["mean"])
        cfg["model"]["std"] = list(norm["std"])
    if remote_ood is not None:
        cfg["model"]["ood"] = dict(remote_ood)
    elif "ood_enabled" in inf_cfg and not inf_cfg.get("ood_enabled"):
        cfg["model"].setdefault("ood", {})["enabled"] = False
    if config_path is not None and config_path.is_file():
        config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return True


def pull_approved_model_if_newer(
    api_url: str,
    model_path: Path,
    cfg: dict,
    config_path: Path | None = None,
    timeout_s: float = 10.0,
    quiet: bool = False,
) -> bool:
    """Download approved model.pt2 if SHA-256 differs, and always keep OOD/inference config synced."""
    base = api_url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/model/latest", timeout=timeout_s) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        if not quiet:
            print(f"[MODEL] Could not check approved model ({exc}); using local model.", flush=True)
        return False

    if not manifest.get("approved"):
        if not quiet:
            print("[MODEL] No backend-approved model published yet; using local model.", flush=True)
        return False

    expected_sha = manifest["sha256"]
    if model_path.is_file() and _file_sha256(model_path) == expected_sha:
        if _apply_remote_inference_config(manifest, model_path, cfg, config_path=config_path):
            ood = cfg.get("model", {}).get("ood") or {}
            print(
                f"[MODEL] Hot-synced inference/OOD config for {manifest.get('version')} "
                f"(ood_enabled={ood.get('enabled')}, E_th={ood.get('energy_threshold')}).",
                flush=True,
            )
        elif not quiet:
            print(f"[MODEL] Local model already matches approved {manifest.get('version')}.", flush=True)
        return False

    dl_url = manifest.get("download_url", "/api/model/latest/download")
    if dl_url.startswith("/"):
        dl_url = base + dl_url

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".pt2.tmp")
    try:
        with urllib.request.urlopen(dl_url, timeout=max(timeout_s, 30.0)) as resp:
            tmp_path.write_bytes(resp.read())
        got_sha = _file_sha256(tmp_path)
        if got_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch (got {got_sha[:12]}, expected {expected_sha[:12]})")
        tmp_path.replace(model_path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"[MODEL] Approved model download failed ({exc}); keeping local model.", flush=True)
        return False

    _apply_remote_inference_config(manifest, model_path, cfg, config_path=config_path)

    print(
        f"[MODEL] Pulled approved model {manifest.get('version')} "
        f"(sha256={expected_sha[:12]}...) to {model_path}",
        flush=True,
    )
    return True


def encode_multipart_form(fields: dict[str, str], file_field: str, filename: str, file_bytes: bytes) -> tuple[bytes, str]:
    """Build a standard multipart/form-data HTTP body with zero external dependencies."""
    boundary = f"----WasteX{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for key, val in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n{val}\r\n'.encode("utf-8"))
    chunks.append(f"--{boundary}\r\n".encode("ascii"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def post_capture(api_url: str, img_bytes: bytes, filename: str, metadata: dict[str, str], timeout_s: float = 5.0) -> dict:
    """Send captured JPEG and prediction metadata to the PC FastAPI backend."""
    endpoint = api_url.rstrip("/") + "/api/captures"
    body, content_type = encode_multipart_form(metadata, "image", filename, img_bytes)
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": content_type, "Content-Length": str(len(body))},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def queue_capture(queue_dir: Path, img_bytes: bytes, metadata: dict[str, str]) -> Path:
    """Persist capture locally when the PC backend is offline."""
    queue_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    jpg_path = queue_dir / f"{stem}.jpg"
    meta_path = queue_dir / f"{stem}.json"
    jpg_path.write_bytes(img_bytes)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return jpg_path


def sync_pending_uploads(api_url: str, queue_dir: Path, timeout_s: float = 5.0) -> int:
    """Upload queued offline captures in chronological order."""
    if not queue_dir.is_dir():
        return 0
    sent = 0
    for meta_path in sorted(queue_dir.glob("*.json")):
        jpg_path = meta_path.with_suffix(".jpg")
        if not jpg_path.is_file():
            meta_path.unlink(missing_ok=True)
            continue
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            resp = post_capture(api_url, jpg_path.read_bytes(), jpg_path.name, metadata, timeout_s=timeout_s)
            bin_info = resp.get("bin") or {}
            print(
                f"[SYNC] Uploaded {jpg_path.name} -> id={resp['capture']['id']} "
                f"({bin_info.get('bin_name', '-')}: {bin_info.get('current_count', '-')}/{bin_info.get('capacity', '-')})",
                flush=True,
            )
            jpg_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            sent += 1
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[SYNC] Stopped ({exc}); remaining items stay queued.", flush=True)
            break
    return sent


def classify_with_raw_logits(model, preprocess, crops: list[np.ndarray], classes: list[str], use_tta: bool = False):
    """Run raw-logit model across crops (with optional 4-angle TTA) and derive softmax confidence."""
    import torch

    t0 = time.perf_counter()
    logits_sum = np.zeros(len(classes), dtype=np.float64)
    n_views = 0
    with torch.no_grad():
        for crop_bgr in crops:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_im = Image.fromarray(rgb)
            views = [pil_im] if not use_tta else [
                pil_im,
                pil_im.rotate(90),
                pil_im.rotate(180),
                pil_im.rotate(270),
            ]
            batch = torch.stack([preprocess(v) for v in views])
            logits_np = model(batch).cpu().numpy()
            logits_sum += logits_np.sum(axis=0)
            n_views += len(views)

    mean_logits = logits_sum / max(n_views, 1)
    exps = np.exp(mean_logits - mean_logits.max())
    probs = exps / exps.sum()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    order = np.argsort(-probs)
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1_prob = float(probs[top1_idx])
    margin = float(probs[top1_idx] - probs[top2_idx])
    return classes[top1_idx], top1_prob, margin, probs, mean_logits, elapsed_ms


def evaluate_ood_gate(
    raw_logits: np.ndarray,
    probs: np.ndarray,
    cfg: dict,
) -> dict:
    """Compute post-hoc free energy and check OOD / uncertainty thresholds from config."""
    ood_cfg = cfg.get("model", {}).get("ood") or {}
    t = max(float(ood_cfg.get("temperature", 1.0)), 1e-4)
    scaled = raw_logits / t
    m = float(np.max(scaled))
    energy = float(-t * (m + np.log(np.exp(scaled - m).sum())))

    order = np.argsort(-probs)
    top1_prob = float(probs[int(order[0])])
    margin = float(probs[int(order[0])] - probs[int(order[1])]) if len(probs) > 1 else top1_prob

    if not bool(ood_cfg.get("enabled", False)):
        return {
            "enabled": False,
            "is_ood": False,
            "is_uncertain": False,
            "ood_score": round(energy, 4),
            "reason": "ood_disabled",
            "action": "sort_and_flag",
            "uncertain_action": "sort_and_flag",
        }

    e_thresh = ood_cfg.get("energy_threshold")
    min_conf = float(ood_cfg.get("min_confidence", 0.55))
    min_margin = float(ood_cfg.get("min_margin", 0.15))
    is_ood = e_thresh is not None and energy > float(e_thresh)
    is_uncertain = (not is_ood) and (top1_prob < min_conf or margin < min_margin)
    reason = "energy_ood" if is_ood else ("low_conf_or_margin" if is_uncertain else "confident_id")
    return {
        "enabled": True,
        "is_ood": bool(is_ood),
        "is_uncertain": bool(is_uncertain),
        "ood_score": round(energy, 4),
        "reason": reason,
        "action": str(ood_cfg.get("action", "hold_and_notify")),
        "uncertain_action": str(ood_cfg.get("uncertain_action", "hold_and_notify")),
    }


def process_and_upload(
    crops: list[np.ndarray],
    cfg: dict,
    model,
    preprocess,
    api_url: str,
    timeout_s: float,
    queue_dir: Path,
    device_id: str,
    actuate: bool = False,
    dry_run_servos: bool = False,
    reporter: StatusReporter | None = None,
) -> tuple[bool, str | None]:
    """Classify captured pan crops, run OOD/uncertainty gate, upload to PC, and optionally sort.

    Returns (did_actuate, hold_kind) where hold_kind is 'ood', 'uncertain', or None.
    """
    classes = list(cfg["model"]["classes"])
    use_tta = bool(cfg["model"].get("use_tta", False))
    captured_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    ood_res = {
        "is_ood": False,
        "is_uncertain": False,
        "ood_score": None,
        "reason": "no_model",
        "action": "sort_and_flag",
        "uncertain_action": "sort_and_flag",
    }
    if model is not None:
        if reporter is not None:
            reporter.report("CLASSIFYING", "Running local PyTorch inference...", force=True)
        label, prob, margin, probs, raw_logits, inf_ms = classify_with_raw_logits(
            model, preprocess, crops, classes, use_tta=use_tta
        )
        ood_res = evaluate_ood_gate(raw_logits, probs, cfg)
        ood_tag = " [OOD]" if ood_res["is_ood"] else (" [UNCERTAIN]" if ood_res["is_uncertain"] else "")
        print(
            f"[CLASSIFY] pred={label} conf={prob*100:.1f}% margin={margin*100:.1f}% "
            f"E={ood_res['ood_score']:.2f}{ood_tag} ({inf_ms:.0f}ms)",
            flush=True,
        )
        hold_ood = bool(ood_res["is_ood"] and ood_res["action"] == "hold_and_notify")
        hold_uncertain = bool(
            ood_res["is_uncertain"] and ood_res.get("uncertain_action", "hold_and_notify") == "hold_and_notify"
        )
        hold_kind = "ood" if hold_ood else ("uncertain" if hold_uncertain else None)
        upload_label = "unknown" if hold_ood else label
        metadata = {
            "predicted_class": upload_label,
            "confidence": f"{prob:.6f}",
            "margin": f"{margin:.6f}",
            "probabilities_json": json.dumps({c: round(float(p), 6) for c, p in zip(classes, probs)}),
            "raw_logits_json": json.dumps({c: round(float(v), 6) for c, v in zip(classes, raw_logits)}),
            "device_id": device_id,
            "captured_at": captured_at,
            "sorted_to_bin": "false" if hold_kind else "true",
            "bin_name": "" if hold_kind else label,
            "is_ood": "true" if ood_res["is_ood"] else "false",
            "is_uncertain": "true" if ood_res["is_uncertain"] else "false",
            "ood_score": f"{ood_res['ood_score']:.4f}" if ood_res["ood_score"] is not None else "",
            "ood_reason": str(ood_res["reason"]),
        }
    else:
        hold_kind = None
        label, prob, margin = "unclassified", 0.0, 0.0
        upload_label = label
        metadata = {
            "predicted_class": label,
            "confidence": "0.0",
            "device_id": device_id,
            "captured_at": captured_at,
            "sorted_to_bin": "false",
        }

    ok, buf = cv2.imencode(".jpg", crops[0], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame")
    img_bytes = buf.tobytes()
    fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{upload_label}_{int(prob * 100)}.jpg"

    event_summary = f"{upload_label} ({prob*100:.1f}%)"
    try:
        if reporter is not None:
            reporter.report("UPLOADING", f"Uploading {event_summary} to PC...", force=True)
        resp = post_capture(api_url, img_bytes, fname, metadata, timeout_s=timeout_s)
        cap_id = resp["capture"]["id"]
        b = resp.get("bin") or {}
        fill_msg = f" | bin {b['bin_name']}: {b['current_count']}/{b['capacity']} ({b['fill_pct']}%)" if b else ""
        alert_msg = " [NEAR FULL!]" if b.get("is_near_full") else ""
        print(f"[UPLOAD] Sent to PC -> id={cap_id}{fill_msg}{alert_msg}", flush=True)
        event_summary = f"id={cap_id}: {upload_label} ({prob*100:.1f}%)"
        sync_pending_uploads(api_url, queue_dir, timeout_s=timeout_s)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        queued = queue_capture(queue_dir, img_bytes, metadata)
        print(f"[OFFLINE] PC unreachable ({exc}); queued locally at {queued}", flush=True)
        event_summary = f"queued {upload_label} ({prob*100:.1f}%)"

    if hold_kind == "ood":
        print(f"[OOD_HOLD] Unknown item held on pan (top1={label} {prob*100:.1f}%, E={ood_res['ood_score']}). Remove manually.", flush=True)
        if reporter is not None:
            reporter.report(
                "OOD_HOLD",
                f"Unknown object on pan (E={ood_res['ood_score']}, top1={label} {prob*100:.0f}%): please remove manually",
                last_event=event_summary,
                force=True,
            )
        return False, "ood"

    if hold_kind == "uncertain":
        print(
            f"[UNCERTAIN_HOLD] Low-confidence/margin item held on pan (top1={label} {prob*100:.1f}%, margin={margin*100:.1f}%). Remove manually.",
            flush=True,
        )
        if reporter is not None:
            reporter.report(
                "UNCERTAIN_HOLD",
                f"Uncertain item on pan ({label} {prob*100:.0f}%, margin={margin*100:.0f}%): please remove manually",
                last_event=event_summary,
                force=True,
            )
        return False, "uncertain"

    did_actuate = False
    if (actuate or dry_run_servos) and model is not None:
        if label in cfg.get("bins", {}):
            if reporter is not None:
                reporter.report(
                    "SORTING",
                    f"Actuating servos for {label} ({prob*100:.1f}%)...",
                    last_event=event_summary,
                    force=True,
                )
            actuate_bin(label, cfg, dry_run=dry_run_servos)
            did_actuate = not dry_run_servos
            if not dry_run_servos:
                post_wait_s = float(cfg.get("trigger", {}).get("post_sort_wait_s", 0.8))
                time.sleep(post_wait_s)
        else:
            print(f"[WARN] No servo bin angle configured for '{label}'; skipping servo move.", flush=True)
    elif reporter is not None:
        reporter.report("IDLE_READY", f"Captured {event_summary}", last_event=event_summary, force=True)
    return did_actuate, None


def load_local_model(cfg: dict):
    """Load and warm up the local .pt2 model and matching preprocessing pipeline."""
    import torch

    model_path = Path(cfg["model"]["path"])
    print(f"Loading model: {model_path}", flush=True)
    loaded = torch.export.load(str(model_path)).module()
    preprocess = build_preprocess(cfg["model"])
    sz = int(cfg["model"].get("input_size", 224))
    with torch.no_grad():
        _ = loaded(torch.zeros(1, 3, sz, sz))
    return loaded, preprocess


def run_capture_auto(
    cap,
    cfg: dict,
    config_path: Path,
    model,
    preprocess,
    api_url: str,
    timeout_s: float,
    queue_dir: Path,
    device_id: str,
    actuate: bool,
    once: bool,
    skip_model_sync: bool = False,
    dry_run_servos: bool = False,
    reporter: StatusReporter | None = None,
) -> None:
    """Trigger capture automatically when a real object (not a shadow) settles on the pan."""
    cam_cfg = cfg["camera"]
    t_cfg = cfg["trigger"]
    pc_cfg = cfg.get("pc_api", {})
    vote_frames = int(cfg["model"].get("vote_frames", 2))
    poll_interval_s = float(pc_cfg.get("model_poll_interval_s", 30.0))

    thumb_sz = int(t_cfg.get("thumb_size", 160))
    px_thresh = float(t_cfg.get("pixel_diff_thresh", 15))
    grad_thresh = float(t_cfg.get("grad_thresh", 18.0))
    dog_thresh = float(t_cfg.get("dog_thresh", 6.0))
    exit_ratio = float(t_cfg.get("exit_ratio", 0.020))
    motion_thresh = float(t_cfg.get("motion_thresh", 0.006))
    empty_max_edge = float(t_cfg.get("empty_max_edge", 0.015))
    empty_max_ref_dog = float(t_cfg.get("empty_max_ref_dog", 0.060))
    settle_sec = float(t_cfg.get("settle_seconds", 0.70))
    period_s = 1.0 / float(t_cfg.get("loop_hz", 12.0))

    ref_feats = load_empty_reference(t_cfg, cam_cfg)
    if reporter is not None:
        reporter.report("WAIT_EMPTY", "Checking empty pan baseline...", force=True)
    bg = capture_empty_baseline(
        cap, cam_cfg, thumb_sz, px_thresh, motion_thresh, empty_max_edge,
        grad_thresh=grad_thresh, dog_thresh=dog_thresh, ref_feats=ref_feats,
        ref_dog_max=empty_max_ref_dog,
        on_wait=(
            lambda e, r, m: reporter.report(
                "WAIT_EMPTY",
                "Waiting for empty, still pan",
                {"edge": round(float(e), 4), "ref_dog": round(float(r), 4), "mot": round(float(m), 3)},
            )
        ) if reporter is not None else None,
    )
    prev = bg
    state = "IDLE"
    still_since = None
    clear_since = None
    hold_kind_active: str | None = None
    last_sync_check = time.monotonic()
    ref_tag = f" + ref({t_cfg['empty_ref_path']})" if ref_feats is not None else ""
    print(f"[READY] Auto capture active (edge={float(bg['edge']):.4f}{ref_tag}). Place an item on the pan...", flush=True)
    if reporter is not None:
        reporter.report(
            "IDLE_READY",
            "Auto capture active — place item on pan",
            {"edge": round(float(bg["edge"]), 4)},
            force=True,
        )

    while True:
        t0 = time.monotonic()
        crop = grab_pan_crop(cap, cam_cfg, flush=0)
        curr = extract_pan_features(crop, thumb_sz, grad_thresh=grad_thresh)
        is_present, fg_ratio, struct_ratio, chroma_ratio, edge_delta = evaluate_pan_presence(
            curr, bg, t_cfg, ref=ref_feats
        )
        mot_ratio = diff_ratio(curr["zm"], prev["zm"], px_thresh)  # type: ignore[arg-type]
        prev = curr
        live_metrics = {
            "edge": round(float(curr["edge"]), 4),
            "fg": round(float(fg_ratio), 3),
            "struct": round(float(struct_ratio), 3),
            "mot": round(float(mot_ratio), 3),
        }

        if state == "IDLE":
            if is_present:
                state = "SETTLING"
                still_since = None
                print(
                    f"[DETECT] Object entered (fg={fg_ratio:.3f}, struct={struct_ratio:.3f}, chroma={chroma_ratio:.3f}, dedge={edge_delta:+.4f})...",
                    flush=True,
                )
                if reporter is not None:
                    reporter.report("SETTLING", "Item detected — waiting for it to settle...", live_metrics, force=True)
            else:
                if fg_ratio < 0.012 and struct_ratio < 0.006 and chroma_ratio < 0.010 and mot_ratio < motion_thresh and float(curr["edge"]) <= empty_max_edge:
                    for key in ("zm", "dog", "ab"):
                        bg[key] = 0.98 * bg[key] + 0.02 * curr[key]  # type: ignore[operator]
                    bg["edge"] = 0.98 * float(bg["edge"]) + 0.02 * float(curr["edge"])
                if reporter is not None:
                    reporter.report("IDLE_READY", "Waiting for next item on pan", live_metrics)
                if poll_interval_s > 0 and (time.monotonic() - last_sync_check) >= poll_interval_s:
                    last_sync_check = time.monotonic()
                    if not _check_wastex_health(api_url, timeout_s=1.5):
                        discovered = discover_pc_api_url(api_url, cfg=cfg, config_path=config_path)
                        if discovered != api_url:
                            api_url = discovered
                            if reporter is not None:
                                reporter.set_api_url(api_url)
                    if any(queue_dir.glob("*.json")) if queue_dir.is_dir() else False:
                        sync_pending_uploads(api_url, queue_dir, timeout_s=timeout_s)
                    if model is not None and not skip_model_sync:
                        model_path = Path(cfg["model"]["path"])
                        if pull_approved_model_if_newer(
                            api_url, model_path, cfg, config_path=config_path, timeout_s=max(timeout_s, 10.0), quiet=True
                        ):
                            model, preprocess = load_local_model(cfg)
                            new_mv = _read_local_model_version(cfg)
                            if reporter is not None:
                                reporter.set_model_version(new_mv)
                                reporter.report(
                                    "IDLE_READY",
                                    "Hot-reloaded new approved model",
                                    live_metrics,
                                    last_event=f"model updated -> {new_mv}",
                                    force=True,
                                )
                            print(f"[MODEL] Hot-reloaded new approved model {new_mv} (classes={cfg['model']['classes']}).", flush=True)

        elif state == "SETTLING":
            if not is_present and fg_ratio < exit_ratio:
                state = "IDLE"
                still_since = None
                if reporter is not None:
                    reporter.report("IDLE_READY", "Waiting for next item on pan", live_metrics, force=True)
            elif mot_ratio <= motion_thresh:
                if still_since is None:
                    still_since = time.monotonic()
                elif time.monotonic() - still_since >= settle_sec:
                    if not is_present:
                        state = "IDLE"
                        print(
                            f"[SKIP] Shadow/lighting change ignored (struct={struct_ratio:.4f}, chroma={chroma_ratio:.4f}, dedge={edge_delta:+.4f}).",
                            flush=True,
                        )
                        if reporter is not None:
                            reporter.report("IDLE_READY", "Ignored shadow/lighting change", live_metrics, force=True)
                    else:
                        n_frames = vote_frames if model is not None else 1
                        crops = [crop] + [grab_pan_crop(cap, cam_cfg, flush=0) for _ in range(n_frames - 1)]
                        did_actuate, held_kind = process_and_upload(
                            crops, cfg, model, preprocess, api_url, timeout_s,
                            queue_dir, device_id, actuate, dry_run_servos=dry_run_servos, reporter=reporter,
                        )
                        if once:
                            return
                        if did_actuate:
                            # Discard buffered mid-tilt frames and seed motion detector after servo return.
                            prev = extract_pan_features(grab_pan_crop(cap, cam_cfg, flush=4), thumb_sz, grad_thresh=grad_thresh)
                        state = "WAIT_CLEAR"
                        hold_kind_active = held_kind
                        if reporter is not None and not held_kind:
                            reporter.report("WAIT_CLEAR", "Waiting for pan to clear after sort...", live_metrics, force=True)
                    still_since = None
                    clear_since = None
                else:
                    if reporter is not None:
                        reporter.report("SETTLING", "Item settling before capture...", live_metrics)
            else:
                still_since = None
                if reporter is not None:
                    reporter.report("SETTLING", "Waiting for motion to stop...", live_metrics)

        elif state == "WAIT_CLEAR":
            ref_ok = ref_feats is None or diff_ratio(curr["dog"], ref_feats["dog"], dog_thresh) <= empty_max_ref_dog
            if not is_present and fg_ratio < exit_ratio and mot_ratio <= motion_thresh:
                state = "IDLE"
                clear_since = None
                hold_kind_active = None
                print("[READY] Pan cleared. Waiting for next item...", flush=True)
                if reporter is not None:
                    reporter.report("IDLE_READY", "Pan cleared — ready for next item", live_metrics, force=True)
            elif float(curr["edge"]) <= empty_max_edge and ref_ok and mot_ratio <= motion_thresh:
                if clear_since is None:
                    clear_since = time.monotonic()
                elif time.monotonic() - clear_since >= 0.5:
                    bg = curr
                    if actuate and ref_feats is not None:
                        ref_feats = curr
                    state = "IDLE"
                    clear_since = None
                    hold_kind_active = None
                    print("[READY] Baseline refreshed. Waiting for next item...", flush=True)
                    if reporter is not None:
                        reporter.report("IDLE_READY", "Baseline refreshed — ready for next item", live_metrics, force=True)
            else:
                clear_since = None
                if reporter is not None:
                    if hold_kind_active == "ood":
                        reporter.report("OOD_HOLD", "Unknown object still on pan — remove manually", live_metrics)
                    elif hold_kind_active == "uncertain":
                        reporter.report("UNCERTAIN_HOLD", "Uncertain item still on pan — remove manually", live_metrics)
                    else:
                        reporter.report("WAIT_CLEAR", "Waiting for pan to clear / match empty baseline...", live_metrics)

        dt = time.monotonic() - t0
        if dt < period_s:
            time.sleep(period_s - dt)


def run_capture_manual(
    cap,
    cfg: dict,
    model,
    preprocess,
    api_url: str,
    timeout_s: float,
    queue_dir: Path,
    device_id: str,
    actuate: bool,
    once: bool,
    dry_run_servos: bool = False,
) -> None:
    """Capture and send on user keypress."""
    cam_cfg = cfg["camera"]
    vote_frames = int(cfg["model"].get("vote_frames", 2)) if model is not None else 1

    if once:
        crops = [grab_pan_crop(cap, cam_cfg, flush=3)] + [
            grab_pan_crop(cap, cam_cfg, flush=0) for _ in range(vote_frames - 1)
        ]
        process_and_upload(
            crops, cfg, model, preprocess, api_url, timeout_s,
            queue_dir, device_id, actuate, dry_run_servos=dry_run_servos,
        )
        return

    print("[MANUAL] Enter=capture & send | 's'=sync offline queue | 'q'=quit", flush=True)
    while True:
        cmd = input("> ").strip().lower()
        if cmd == "q":
            break
        if cmd == "s":
            sent = sync_pending_uploads(api_url, queue_dir, timeout_s=timeout_s)
            print(f"[SYNC] Sent {sent} queued capture(s).", flush=True)
            continue
        crops = [grab_pan_crop(cap, cam_cfg, flush=3)] + [
            grab_pan_crop(cap, cam_cfg, flush=0) for _ in range(vote_frames - 1)
        ]
        process_and_upload(
            crops, cfg, model, preprocess, api_url, timeout_s,
            queue_dir, device_id, actuate, dry_run_servos=dry_run_servos,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="WasteX Pi Image Capture & PC Upload App")
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG_PATH)
    parser.add_argument("--mode", choices=("auto", "manual", "sync"), default="manual")
    parser.add_argument("--pc-url", type=str, default=None, help="Override PC FastAPI URL, e.g. http://192.168.137.1:8000")
    parser.add_argument("--no-model", action="store_true", help="Skip local .pt2 inference and upload raw capture only")
    parser.add_argument("--skip-model-sync", action="store_true", help="Do not check PC backend for an approved model update")
    parser.add_argument("--actuate", action="store_true", help="Also move servos if bin angles are configured")
    parser.add_argument("--dry-run-servos", action="store_true", help="Print servo move sequence without moving hardware")
    parser.add_argument("--once", action="store_true", help="Capture and upload a single item, then exit")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    pc_cfg = cfg.get("pc_api", {})
    api_url = args.pc_url or pc_cfg.get("url", "http://192.168.137.1:8000")
    timeout_s = float(pc_cfg.get("timeout_s", 5.0))
    device_id = str(pc_cfg.get("device_id", "pi4"))
    queue_dir = Path(pc_cfg.get("queue_dir", "/home/dhruba/trash_sorter/pending_uploads"))

    if args.mode == "sync":
        sent = sync_pending_uploads(api_url, queue_dir, timeout_s=timeout_s)
        print(f"[SYNC] Completed ({sent} uploaded).")
        return

    reporter = StatusReporter(api_url, device_id)
    reporter.report("STARTING", "Centering servos and loading model...", force=True)

    if args.actuate:
        center_all_servos(cfg, dry_run=False, hold_s=2.0)

    if not args.pc_url:
        discovered = discover_pc_api_url(api_url, cfg=cfg, config_path=args.config)
        if discovered != api_url:
            api_url = discovered
            reporter.set_api_url(api_url)

    sync_pending_uploads(api_url, queue_dir, timeout_s=timeout_s)

    model = None
    preprocess = None
    if not args.no_model:
        model_path = Path(cfg["model"]["path"])
        if not args.skip_model_sync:
            pull_approved_model_if_newer(
                api_url, model_path, cfg, config_path=args.config, timeout_s=max(timeout_s, 10.0)
            )
        reporter.set_model_version(_read_local_model_version(cfg))
        model, preprocess = load_local_model(cfg)

    cap = open_camera(cfg["camera"])
    try:
        if args.mode == "auto":
            run_capture_auto(
                cap, cfg, args.config, model, preprocess, api_url, timeout_s,
                queue_dir, device_id, args.actuate, args.once, args.skip_model_sync, args.dry_run_servos,
                reporter=reporter,
            )
        else:
            reporter.report("IDLE_READY", "Manual capture mode active", force=True)
            run_capture_manual(
                cap, cfg, model, preprocess, api_url, timeout_s,
                queue_dir, device_id, args.actuate, args.once, args.dry_run_servos,
            )
    except KeyboardInterrupt:
        print("\nStopping capture app...", flush=True)
    finally:
        cap.release()
        if args.actuate:
            center_all_servos(cfg, dry_run=False)
            set_pin_pulldown(int(cfg["servo1"]["bcm_pin"]))
            set_pin_pulldown(int(cfg["servo2"]["bcm_pin"]))
        reporter.close()
        print("Exited cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
