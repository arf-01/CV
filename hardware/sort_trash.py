import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

DEFAULT_CFG_PATH = Path("/home/dhruba/trash_sorter/calibration.json")
LOG_DIR = Path("/home/dhruba/trash_sorter/logs")
HW_PWM_CHANNEL_BY_PIN = {18: 0, 12: 0, 13: 1, 19: 1}


def _pwm_chip_sort_key(chip: Path) -> tuple[int, str]:
    """Prefer primary SoC PWM controllers before auxiliary PWM devices."""
    try:
        uevent = (chip / "device" / "uevent").read_text(encoding="utf-8", errors="ignore").lower()
        is_soc = 0 if any(k in uevent for k in ("bcm2835", "rp1", "pwm")) else 1
    except OSError:
        is_soc = 1
    return (is_soc, chip.name)


def _pwm_channel_writable(chan_dir: Path) -> bool:
    return all((chan_dir / f).exists() and os.access(chan_dir / f, os.W_OK) for f in ("duty_cycle", "period", "enable"))


def _find_hw_pwm_channel(bcm_pin: int) -> Path | None:
    """Return writable /sys/class/pwm/pwmchip*/pwm<ch> path for a hardware PWM pin, or None."""
    ch = HW_PWM_CHANNEL_BY_PIN.get(int(bcm_pin))
    if ch is None:
        return None
    pwm_root = Path("/sys/class/pwm")
    if not pwm_root.is_dir():
        return None
    for chip in sorted(pwm_root.glob("pwmchip*"), key=_pwm_chip_sort_key):
        try:
            npwm = int((chip / "npwm").read_text(encoding="utf-8").strip())
        except Exception:
            continue
        if ch >= npwm:
            continue
        chan_dir = chip / f"pwm{ch}"
        if _pwm_channel_writable(chan_dir):
            return chan_dir
        if not chan_dir.exists():
            try:
                (chip / "export").write_text(f"{ch}\n", encoding="utf-8")
            except OSError:
                continue
        # Wait for both sysfs creation and udev (99-pwm.rules) group write permissions.
        for _ in range(40):
            if _pwm_channel_writable(chan_dir):
                return chan_dir
            time.sleep(0.025)
    return None


def set_pin_pulldown(bcm_pin: int) -> None:
    if _find_hw_pwm_channel(bcm_pin) is not None:
        # Leave hardware PWM pinmux intact; disable PWM outputs 0V cleanly.
        return
    subprocess.run(["pinctrl", "set", str(bcm_pin), "op", "dl"], check=False)


def _angle_to_duty_ns(scfg: dict, deg: float) -> tuple[int, int]:
    clamped = max(0.0, min(180.0, float(deg)))
    min_pw = float(scfg.get("min_pulse_width_s", 0.0006))
    max_pw = float(scfg.get("max_pulse_width_s", 0.0024))
    frame_s = float(scfg.get("frame_width_s", 0.020))
    pulse_s = min_pw + (clamped / 180.0) * (max_pw - min_pw)
    return int(round(frame_s * 1_000_000_000)), int(round(pulse_s * 1_000_000_000))


def _run_servo_steps_hw(chan_dir: Path, scfg: dict, steps: list[tuple[float, float]]) -> None:
    try:
        (chan_dir / "enable").write_text("0\n", encoding="utf-8")
    except OSError:
        pass
    period_ns, _ = _angle_to_duty_ns(scfg, 90.0)
    (chan_dir / "duty_cycle").write_text("0\n", encoding="utf-8")
    (chan_dir / "period").write_text(f"{period_ns}\n", encoding="utf-8")
    (chan_dir / "enable").write_text("1\n", encoding="utf-8")
    time.sleep(0.025)
    try:
        for deg, hold_s in steps:
            _, duty_ns = _angle_to_duty_ns(scfg, deg)
            (chan_dir / "duty_cycle").write_text(f"{duty_ns}\n", encoding="utf-8")
            time.sleep(float(hold_s))
    finally:
        try:
            # Zero duty cycle for >= 2 full 20ms frames before disabling PWM so an
            # in-flight 1.5ms pulse isn't chopped into a narrow glitch spike.
            (chan_dir / "duty_cycle").write_text("0\n", encoding="utf-8")
            time.sleep(0.05)
            (chan_dir / "enable").write_text("0\n", encoding="utf-8")
        except OSError:
            pass


def _make_servo(scfg: dict):
    from gpiozero import AngularServo

    pin_factory = None
    backend_name = "default-sw-pwm"
    try:
        from gpiozero.pins.pigpio import PiGPIOFactory

        pin_factory = PiGPIOFactory()
        backend_name = "pigpio"
    except Exception:
        pass

    pin = int(scfg["bcm_pin"])
    print(f"[SERVO] WARN: HW PWM sysfs unavailable for GPIO {pin}; falling back to gpiozero ({backend_name}).", flush=True)
    return AngularServo(
        pin,
        initial_angle=None,
        min_angle=0,
        max_angle=180,
        min_pulse_width=float(scfg.get("min_pulse_width_s", 0.0006)),
        max_pulse_width=float(scfg.get("max_pulse_width_s", 0.0024)),
        frame_width=float(scfg.get("frame_width_s", 0.020)),
        pin_factory=pin_factory,
    )


def _expand_ramp_steps(
    start_deg: float,
    waypoints: list[tuple[float, float]],
    speed_deg_per_s: float = 110.0,
    step_interval_s: float = 0.025,
) -> list[tuple[float, float]]:
    """Expand (target_deg, hold_s) waypoints into smooth intermediate angular steps."""
    if speed_deg_per_s <= 0 or step_interval_s <= 0:
        return list(waypoints)

    curr = float(start_deg)
    step_deg = max(0.5, float(speed_deg_per_s) * float(step_interval_s))
    expanded: list[tuple[float, float]] = [(curr, 0.05)]
    for target, hold_s in waypoints:
        target = float(target)
        delta = target - curr
        if abs(delta) > 1.0:
            n_steps = max(1, int(round(abs(delta) / step_deg)))
            for i in range(1, n_steps):
                expanded.append((curr + delta * (i / n_steps), float(step_interval_s)))
        expanded.append((target, float(hold_s)))
        curr = target
    return expanded


def _run_servo_steps(scfg: dict, steps: list[tuple[float, float]]) -> None:
    """Drive a single servo through (angle_deg, hold_s) steps using hardware PWM if available."""
    bcm_pin = int(scfg["bcm_pin"])
    chan_dir = _find_hw_pwm_channel(bcm_pin)
    if chan_dir is not None:
        _run_servo_steps_hw(chan_dir, scfg, steps)
        return

    servo = _make_servo(scfg)
    try:
        for deg, hold_s in steps:
            servo.angle = float(deg)
            time.sleep(float(hold_s))
        servo.detach()
    finally:
        servo.close()
        set_pin_pulldown(bcm_pin)


def move_servo_step(scfg: dict, target_deg: float, hold_s: float) -> None:
    _run_servo_steps(scfg, [(float(target_deg), float(hold_s))])


def center_all_servos(cfg: dict, dry_run: bool = False, hold_s: float = 2.0) -> None:
    for key in ("servo1", "servo2"):
        scfg = cfg[key]
        neutral = float(scfg["neutral_deg"])
        pin = int(scfg["bcm_pin"])
        if dry_run:
            print(f"[DRY-RUN] Would center {key} (GPIO {pin}) -> {neutral:g} deg")
        else:
            hw = _find_hw_pwm_channel(pin)
            mode = str(hw) if hw is not None else "gpiozero-sw"
            print(f"[SERVO] Centering {key} (GPIO {pin}) -> {neutral:g} deg ({mode})", flush=True)
            move_servo_step(scfg, neutral, hold_s)


def actuate_bin(label: str, cfg: dict, dry_run: bool = False) -> None:
    bcfg = cfg["bins"][label]
    s1_cfg = cfg["servo1"]
    s2_cfg = cfg["servo2"]
    motion = cfg.get("servo_motion") or {}
    speed_deg_s = float(motion.get("speed_deg_per_s", 110.0))
    step_dt = float(motion.get("step_interval_s", 0.025))

    s1_neutral = float(s1_cfg["neutral_deg"])
    s2_neutral = float(s2_cfg["neutral_deg"])
    s1_target = float(bcfg["servo1_deg"])
    s2_target = float(bcfg["servo2_deg"])
    hold_s = float(bcfg.get("hold_s", 1.5))
    stagger_s = float(bcfg.get("stagger_s", 1.5))
    return_hold_s = max(1.2, stagger_s * 0.8)

    if dry_run:
        print(
            f"[DRY-RUN] Sort '{label}' (speed={speed_deg_s:g} deg/s): "
            f"servo1 {s1_neutral:g}->{s1_target:g} ({stagger_s:.1f}s)->{s1_neutral:g} ({return_hold_s:.1f}s), "
            f"then servo2 {s2_neutral:g}->{s2_target:g} ({hold_s:.1f}s)->{s2_neutral:g} ({return_hold_s:.1f}s)",
            flush=True,
        )
        return

    print(
        f"[SERVO] Sorting '{label}' sequentially ({speed_deg_s:g} deg/s): "
        f"servo1->{s1_target:g}->{s1_neutral:g} deg, then servo2->{s2_target:g}->{s2_neutral:g} deg",
        flush=True,
    )
    s1_steps = _expand_ramp_steps(s1_neutral, [(s1_target, stagger_s), (s1_neutral, return_hold_s)], speed_deg_s, step_dt)
    s2_steps = _expand_ramp_steps(s2_neutral, [(s2_target, hold_s), (s2_neutral, return_hold_s)], speed_deg_s, step_dt)
    _run_servo_steps(s1_cfg, s1_steps)
    time.sleep(0.15)
    _run_servo_steps(s2_cfg, s2_steps)


def open_camera(cam_cfg: dict) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(cam_cfg.get("device_index", 0)), cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError("Failed to open webcam")
    fourcc = cam_cfg.get("fourcc", "MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("capture_width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("capture_height", 720)))

    for _ in range(int(cam_cfg.get("warmup_frames", 15))):
        cap.read()
        time.sleep(0.03)
    return cap


def grab_pan_crop(cap: cv2.VideoCapture, cam_cfg: dict, flush: int = 1) -> np.ndarray:
    for _ in range(flush):
        cap.grab()
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Failed to read frame from webcam")

    h, w = frame.shape[:2]
    side = min(int(cam_cfg.get("crop_side", 720)), h, w)
    x0 = min(max(0, int(cam_cfg.get("crop_x0", (w - side) // 2))), w - side)
    y0 = min(max(0, int(cam_cfg.get("crop_y0", (h - side) // 2))), h - side)
    return frame[y0 : y0 + side, x0 : x0 + side]


def extract_pan_features(crop_bgr: np.ndarray, size: int, grad_thresh: float = 18.0) -> dict[str, np.ndarray | float]:
    """Compute brightness- and shadow-resistant pan features (zm, edge, DoG, LAB a/b)."""
    small = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    grad = np.maximum(gx[:-1, :], gy[:, :-1])
    edge_ratio = float(np.mean(grad > float(grad_thresh)))
    blur_small = cv2.GaussianBlur(gray, (5, 5), 0)
    blur_large = cv2.GaussianBlur(gray, (21, 21), 0)
    dog = blur_small - blur_large
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[:, :, 1:3]
    return {
        "zm": blur_small - float(np.mean(blur_small)),
        "edge": edge_ratio,
        "dog": dog,
        "ab": ab,
    }


def empty_edge_cap(empty_max_edge: float, ref_feats: dict[str, np.ndarray | float] | None = None) -> float:
    """Allow minor reference pan edge offsets consistent with capture_empty_baseline()."""
    if ref_feats is not None:
        return max(float(empty_max_edge), float(ref_feats["edge"]) + 0.010)
    return float(empty_max_edge)


def diff_ratio(a: np.ndarray, b: np.ndarray, pixel_thresh: float) -> float:
    return float(np.mean(np.abs(a - b) > pixel_thresh))


def chroma_diff_ratio(ab_a: np.ndarray, ab_b: np.ndarray, ab_thresh: float = 8.0) -> float:
    dist = np.linalg.norm(ab_a - ab_b, axis=2)
    return float(np.mean(dist > float(ab_thresh)))


def load_empty_reference(t_cfg: dict, cam_cfg: dict) -> dict[str, np.ndarray | float] | None:
    """Load saved empty-pan reference image features if configured and present."""
    ref_raw = t_cfg.get("empty_ref_path")
    if not ref_raw:
        return None
    ref_path = Path(ref_raw)
    if not ref_path.is_file():
        return None
    img = cv2.imread(str(ref_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    side = min(int(cam_cfg.get("crop_side", 720)), h, w)
    if h != side or w != side:
        x0 = min(max(0, int(cam_cfg.get("crop_x0", (w - side) // 2))), w - side)
        y0 = min(max(0, int(cam_cfg.get("crop_y0", (h - side) // 2))), h - side)
        img = img[y0 : y0 + side, x0 : x0 + side]
    return extract_pan_features(
        img,
        int(t_cfg.get("thumb_size", 160)),
        grad_thresh=float(t_cfg.get("grad_thresh", 18.0)),
    )


def evaluate_pan_presence(
    curr: dict[str, np.ndarray | float],
    bg: dict[str, np.ndarray | float],
    t_cfg: dict,
    ref: dict[str, np.ndarray | float] | None = None,
) -> tuple[bool, float, float, float, float]:
    """Check whether a real object (not just a shadow) is present on the pan."""
    px_thresh = float(t_cfg.get("pixel_diff_thresh", 15.0))
    dog_thresh = float(t_cfg.get("dog_thresh", 6.0))
    ab_thresh = float(t_cfg.get("chroma_thresh", 8.0))
    enter_ratio = float(t_cfg.get("enter_ratio", 0.045))
    min_edge_delta = float(t_cfg.get("min_edge_delta", 0.008))
    min_struct = float(t_cfg.get("min_struct_ratio", 0.010))
    min_chroma = float(t_cfg.get("min_chroma_ratio", 0.025))
    min_color_struct = float(t_cfg.get("min_color_struct_ratio", 0.004))

    fg_ratio = diff_ratio(curr["zm"], bg["zm"], px_thresh)  # type: ignore[arg-type]
    struct_ratio = diff_ratio(curr["dog"], bg["dog"], dog_thresh)  # type: ignore[arg-type]
    chroma_ratio = chroma_diff_ratio(curr["ab"], bg["ab"], ab_thresh)  # type: ignore[arg-type]
    edge_delta = float(curr["edge"]) - float(bg["edge"])

    if ref is not None:
        struct_vs_ref = diff_ratio(curr["dog"], ref["dog"], dog_thresh)  # type: ignore[arg-type]
        chroma_vs_ref = chroma_diff_ratio(curr["ab"], ref["ab"], ab_thresh)  # type: ignore[arg-type]
        struct_ratio = max(struct_ratio, struct_vs_ref)
        chroma_ratio = max(chroma_ratio, chroma_vs_ref)
        edge_delta = max(edge_delta, float(curr["edge"]) - float(ref["edge"]))

    has_crisp_object = edge_delta >= min_edge_delta and struct_ratio >= min_struct and fg_ratio >= enter_ratio
    has_colored_object = chroma_ratio >= min_chroma and fg_ratio >= enter_ratio and struct_ratio >= min_color_struct
    return (has_crisp_object or has_colored_object), fg_ratio, struct_ratio, chroma_ratio, edge_delta


def build_preprocess(model_cfg: dict):
    sz = int(model_cfg.get("input_size", 224))
    return transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=model_cfg.get("mean", [0.485, 0.456, 0.406]),
            std=model_cfg.get("std", [0.229, 0.224, 0.225]),
        ),
    ])


def classify_with_raw_logits(model, preprocess, crops: list[np.ndarray], classes: list[str], use_tta: bool = False):
    """Run raw-logit model across crops (with optional 4-angle TTA) and return probs + mean logits."""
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
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    top1_prob = float(probs[top1_idx])
    margin = float(probs[top1_idx] - probs[top2_idx]) if len(order) > 1 else top1_prob
    return classes[top1_idx], top1_prob, margin, probs, mean_logits, elapsed_ms


def classify_crops(model, preprocess, crops: list[np.ndarray], classes: list[str], use_tta: bool = False):
    label, top1_prob, margin, probs, _, elapsed_ms = classify_with_raw_logits(
        model, preprocess, crops, classes, use_tta=use_tta
    )
    return label, top1_prob, margin, probs, elapsed_ms


def evaluate_ood_gate(
    raw_logits: np.ndarray,
    probs: np.ndarray,
    cfg: dict,
) -> dict:
    """Compute post-hoc free energy and check OOD / uncertainty thresholds from config."""
    m_cfg = cfg.get("model") or {}
    ood_cfg = m_cfg.get("ood") or {}
    t = max(float(ood_cfg.get("temperature", 1.0)), 1e-4)
    scaled = raw_logits / t
    m = float(np.max(scaled))
    energy = float(-t * (m + np.log(np.exp(scaled - m).sum())))

    order = np.argsort(-probs)
    top1_prob = float(probs[int(order[0])])
    margin = float(probs[int(order[0])] - probs[int(order[1])]) if len(probs) > 1 else top1_prob

    if not bool(ood_cfg.get("enabled", False)):
        if "confidence_threshold" in m_cfg or "margin_threshold" in m_cfg:
            min_conf = float(m_cfg.get("confidence_threshold", 0.50))
            min_margin = float(m_cfg.get("margin_threshold", 0.15))
            is_uncertain = top1_prob < min_conf or margin < min_margin
            return {
                "enabled": False,
                "is_ood": False,
                "is_uncertain": bool(is_uncertain),
                "ood_score": round(energy, 4),
                "reason": "low_conf_or_margin" if is_uncertain else "ood_disabled",
                "action": "sort_and_flag",
                "uncertain_action": "hold_and_notify",
            }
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
    min_conf = float(ood_cfg.get("min_confidence", m_cfg.get("confidence_threshold", 0.55)))
    min_margin = float(ood_cfg.get("min_margin", m_cfg.get("margin_threshold", 0.15)))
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


def save_snapshot(crop_bgr: np.ndarray, label: str, conf: float) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = LOG_DIR / f"{ts}_{label}_{int(conf * 100)}.jpg"
    cv2.imwrite(str(out), crop_bgr)
    return out


def capture_empty_baseline(
    cap,
    cam_cfg: dict,
    thumb_sz: int,
    px_thresh: float,
    motion_thresh: float,
    empty_max_edge: float,
    grad_thresh: float = 18.0,
    dog_thresh: float = 6.0,
    ref_feats: dict[str, np.ndarray | float] | None = None,
    ref_dog_max: float = 0.060,
    on_wait=None,
) -> dict[str, np.ndarray | float]:
    """Wait until the pan is still and empty (matching saved empty_pan_ref if provided)."""
    prev_feats = extract_pan_features(grab_pan_crop(cap, cam_cfg, flush=2), thumb_sz, grad_thresh=grad_thresh)
    still_since = None
    last_msg = 0.0
    edge_cap = empty_edge_cap(empty_max_edge, ref_feats)

    while True:
        crop = grab_pan_crop(cap, cam_cfg, flush=0)
        curr = extract_pan_features(crop, thumb_sz, grad_thresh=grad_thresh)
        mot = diff_ratio(curr["zm"], prev_feats["zm"], px_thresh)  # type: ignore[arg-type]
        prev_feats = curr

        edge_val = float(curr["edge"])
        ref_struct = diff_ratio(curr["dog"], ref_feats["dog"], dog_thresh) if ref_feats is not None else 0.0  # type: ignore[arg-type]
        matches_ref = ref_feats is None or ref_struct <= ref_dog_max

        if edge_val <= edge_cap and mot <= motion_thresh and matches_ref:
            if still_since is None:
                still_since = time.monotonic()
            elif time.monotonic() - still_since >= 0.5:
                return curr
        else:
            still_since = None
            if time.monotonic() - last_msg >= 2.0:
                print(
                    f"[WAIT] Waiting for empty, still pan (edge={edge_val:.4f}, ref_dog={ref_struct:.4f}, mot={mot:.3f})...",
                    flush=True,
                )
                if on_wait is not None:
                    on_wait(edge_val, ref_struct, mot)
                last_msg = time.monotonic()
        time.sleep(0.08)


def run_auto_loop(cap, model, preprocess, cfg: dict, dry_run: bool, save_logs: bool, debug: bool = False) -> None:
    cam_cfg = cfg["camera"]
    m_cfg = cfg["model"]
    t_cfg = cfg["trigger"]
    classes = list(m_cfg["classes"])

    thumb_sz = int(t_cfg.get("thumb_size", 160))
    px_thresh = float(t_cfg.get("pixel_diff_thresh", 15))
    grad_thresh = float(t_cfg.get("grad_thresh", 18.0))
    dog_thresh = float(t_cfg.get("dog_thresh", 6.0))
    exit_ratio = float(t_cfg.get("exit_ratio", 0.020))
    motion_thresh = float(t_cfg.get("motion_thresh", 0.006))
    empty_max_edge = float(t_cfg.get("empty_max_edge", 0.015))
    empty_max_ref_dog = float(t_cfg.get("empty_max_ref_dog", 0.060))
    settle_sec = float(t_cfg.get("settle_seconds", 0.50))
    period_s = 1.0 / float(t_cfg.get("loop_hz", 12.0))
    post_wait_s = float(t_cfg.get("post_sort_wait_s", 0.8))

    vote_frames = int(m_cfg.get("vote_frames", 2))
    use_tta = bool(m_cfg.get("use_tta", False))

    ref_feats = load_empty_reference(t_cfg, cam_cfg)
    bg = capture_empty_baseline(
        cap, cam_cfg, thumb_sz, px_thresh, motion_thresh, empty_max_edge,
        grad_thresh=grad_thresh, dog_thresh=dog_thresh, ref_feats=ref_feats,
        ref_dog_max=empty_max_ref_dog,
    )
    prev = bg

    state = "IDLE"
    still_since = None
    clear_since = None
    last_dbg = 0.0
    print(f"[READY] Empty pan baseline locked (edge={float(bg['edge']):.4f}). Place an item on the pan (Ctrl+C to stop)...", flush=True)

    while True:
        loop_t0 = time.monotonic()
        crop = grab_pan_crop(cap, cam_cfg, flush=0)
        curr = extract_pan_features(crop, thumb_sz, grad_thresh=grad_thresh)

        is_present, fg_ratio, struct_ratio, chroma_ratio, edge_delta = evaluate_pan_presence(
            curr, bg, t_cfg, ref=ref_feats
        )
        mot_ratio = diff_ratio(curr["zm"], prev["zm"], px_thresh)  # type: ignore[arg-type]
        prev = curr

        if debug and (time.monotonic() - last_dbg >= 2.0 or fg_ratio >= 0.015):
            if time.monotonic() - last_dbg >= 1.0:
                print(
                    f"[DBG] state={state} fg={fg_ratio:.4f} struct={struct_ratio:.4f} chroma={chroma_ratio:.4f} "
                    f"mot={mot_ratio:.4f} edge={float(curr['edge']):.4f} dedge={edge_delta:+.4f}",
                    flush=True,
                )
                last_dbg = time.monotonic()

        edge_cap = empty_edge_cap(empty_max_edge, ref_feats)
        if state == "IDLE":
            if is_present:
                state = "SETTLING"
                still_since = None
                print(
                    f"[DETECT] Object entered (fg={fg_ratio:.3f}, struct={struct_ratio:.3f}, chroma={chroma_ratio:.3f}, dedge={edge_delta:+.4f}); waiting to settle...",
                    flush=True,
                )
            elif fg_ratio < 0.012 and struct_ratio < 0.006 and chroma_ratio < 0.010 and mot_ratio < motion_thresh and float(curr["edge"]) <= edge_cap:
                for key in ("zm", "dog", "ab"):
                    bg[key] = 0.98 * bg[key] + 0.02 * curr[key]  # type: ignore[operator]
                bg["edge"] = 0.98 * float(bg["edge"]) + 0.02 * float(curr["edge"])

        elif state == "SETTLING":
            if not is_present and fg_ratio < exit_ratio:
                state = "IDLE"
                still_since = None
                print("[DETECT] Shadow/pan cleared; back to IDLE.", flush=True)
            elif mot_ratio <= motion_thresh:
                if still_since is None:
                    still_since = time.monotonic()
                elif time.monotonic() - still_since >= settle_sec:
                    if not is_present:
                        state = "IDLE"
                        still_since = None
                        print(
                            f"[SKIP] Shadow/lighting drift ignored (struct={struct_ratio:.4f}, chroma={chroma_ratio:.4f}, dedge={edge_delta:+.4f}).",
                            flush=True,
                        )
                    else:
                        crops = [crop] + [grab_pan_crop(cap, cam_cfg, flush=0) for _ in range(vote_frames - 1)]
                        label, prob, margin, probs, raw_logits, inf_ms = classify_with_raw_logits(
                            model, preprocess, crops, classes, use_tta=use_tta
                        )
                        ood_res = evaluate_ood_gate(raw_logits, probs, cfg)
                        ood_tag = " [OOD]" if ood_res["is_ood"] else (" [UNCERTAIN]" if ood_res["is_uncertain"] else "")
                        prob_str = ", ".join(f"{c}:{p*100:.1f}%" for c, p in zip(classes, probs))
                        print(
                            f"[CLASSIFY] pred={label} ({prob*100:.1f}%, margin={margin*100:.1f}%, E={ood_res['ood_score']:.2f}{ood_tag}, {inf_ms:.0f}ms) | {prob_str}",
                            flush=True,
                        )

                        hold_ood = bool(ood_res["is_ood"] and ood_res["action"] == "hold_and_notify")
                        hold_uncertain = bool(
                            ood_res["is_uncertain"] and ood_res.get("uncertain_action", "hold_and_notify") == "hold_and_notify"
                        )
                        if hold_ood or hold_uncertain:
                            tag = "OOD_HOLD" if hold_ood else "UNCERTAIN_HOLD"
                            print(f"[{tag}] Item held on pan ({ood_res['reason']}). Remove manually.", flush=True)
                            state = "WAIT_CLEAR"
                        else:
                            if save_logs:
                                saved = save_snapshot(crops[0], label, prob)
                                print(f"[LOG] Saved {saved}", flush=True)
                            actuate_bin(label, cfg, dry_run=dry_run)
                            time.sleep(post_wait_s)
                            if not dry_run:
                                bg = capture_empty_baseline(
                                    cap, cam_cfg, thumb_sz, px_thresh, motion_thresh, empty_max_edge,
                                    grad_thresh=grad_thresh, dog_thresh=dog_thresh, ref_feats=ref_feats,
                                    ref_dog_max=empty_max_ref_dog,
                                )
                                prev = bg
                                state = "IDLE"
                                print("[READY] Pan cleared & re-baselined. Waiting for next item...", flush=True)
                            else:
                                state = "WAIT_CLEAR"
                        still_since = None
                        clear_since = None
            else:
                still_since = None

        elif state == "WAIT_CLEAR":
            ref_ok = ref_feats is None or diff_ratio(curr["dog"], ref_feats["dog"], dog_thresh) <= empty_max_ref_dog  # type: ignore[arg-type]
            if not is_present and fg_ratio < exit_ratio and mot_ratio <= motion_thresh:
                state = "IDLE"
                still_since = None
                clear_since = None
                print("[READY] Pan cleared. Waiting for next item...", flush=True)
            elif not is_present and float(curr["edge"]) <= edge_cap and ref_ok and mot_ratio <= motion_thresh:
                if clear_since is None:
                    clear_since = time.monotonic()
                elif time.monotonic() - clear_since >= 0.5:
                    bg = curr
                    if not dry_run and ref_feats is not None:
                        ref_feats = curr
                    state = "IDLE"
                    still_since = None
                    clear_since = None
                    print(f"[READY] Empty pan confirmed (edge={float(curr['edge']):.4f}); re-baselined for next item...", flush=True)
            else:
                clear_since = None

        dt = time.monotonic() - loop_t0
        if dt < period_s:
            time.sleep(period_s - dt)


def run_manual_loop(cap, model, preprocess, cfg: dict, dry_run: bool, save_logs: bool) -> None:
    cam_cfg = cfg["camera"]
    m_cfg = cfg["model"]
    classes = list(m_cfg["classes"])
    vote_frames = int(m_cfg.get("vote_frames", 2))

    print("[MANUAL] Press Enter to capture & sort, or type 'q' + Enter to quit.", flush=True)
    while True:
        cmd = input("> ").strip().lower()
        if cmd == "q":
            break
        crops = [grab_pan_crop(cap, cam_cfg, flush=3)] + [
            grab_pan_crop(cap, cam_cfg, flush=0) for _ in range(vote_frames - 1)
        ]
        label, prob, margin, probs, raw_logits, inf_ms = classify_with_raw_logits(
            model, preprocess, crops, classes, use_tta=bool(m_cfg.get("use_tta", False))
        )
        ood_res = evaluate_ood_gate(raw_logits, probs, cfg)
        ood_tag = " [OOD]" if ood_res["is_ood"] else (" [UNCERTAIN]" if ood_res["is_uncertain"] else "")
        prob_str = ", ".join(f"{c}:{p*100:.1f}%" for c, p in zip(classes, probs))
        print(f"[CLASSIFY] pred={label} ({prob*100:.1f}%, margin={margin*100:.1f}%, E={ood_res['ood_score']:.2f}{ood_tag}, {inf_ms:.0f}ms) | {prob_str}")
        if save_logs:
            saved = save_snapshot(crops[0], "unknown" if ood_res["is_ood"] else label, prob)
            print(f"[LOG] Saved {saved}")
        hold_ood = bool(ood_res["is_ood"] and ood_res["action"] == "hold_and_notify")
        hold_uncertain = bool(
            ood_res["is_uncertain"] and ood_res.get("uncertain_action", "hold_and_notify") == "hold_and_notify"
        )
        if hold_ood or hold_uncertain:
            tag = "OOD_HOLD" if hold_ood else "UNCERTAIN_HOLD"
            print(f"[{tag}] Item held on pan ({ood_res['reason']}); skipping servo actuation.")
        else:
            actuate_bin(label, cfg, dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(description="Automated Pi 4 Trash Sorter")
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG_PATH)
    parser.add_argument("--mode", choices=("auto", "manual"), default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Classify and log without moving servos")
    parser.add_argument("--save-logs", action="store_true", help="Save cropped snapshots of classified items")
    parser.add_argument("--debug", action="store_true", help="Print fg/motion ratios for threshold tuning")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    print("Loading model:", cfg["model"]["path"], flush=True)
    ep = torch.export.load(cfg["model"]["path"])
    model = ep.module()
    preprocess = build_preprocess(cfg["model"])

    # Warm up PyTorch once at startup
    dummy = torch.zeros(1, 3, int(cfg["model"]["input_size"]), int(cfg["model"]["input_size"]))
    with torch.no_grad():
        _ = model(dummy)

    center_all_servos(cfg, dry_run=args.dry_run)
    cap = open_camera(cfg["camera"])

    try:
        if args.mode == "auto":
            run_auto_loop(
                cap, model, preprocess, cfg,
                dry_run=args.dry_run, save_logs=args.save_logs, debug=args.debug,
            )
        else:
            run_manual_loop(cap, model, preprocess, cfg, dry_run=args.dry_run, save_logs=args.save_logs)
    except KeyboardInterrupt:
        print("\nStopping sorter...", flush=True)
    finally:
        cap.release()
        center_all_servos(cfg, dry_run=args.dry_run)
        if not args.dry_run:
            set_pin_pulldown(int(cfg["servo1"]["bcm_pin"]))
            set_pin_pulldown(int(cfg["servo2"]["bcm_pin"]))
        print("Exited cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
