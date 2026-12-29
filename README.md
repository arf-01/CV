# WasteX — 4-Class Smart Waste Sorter

An automated tabletop waste sorter built around a Raspberry Pi 4 Model B, an overhead 720p USB webcam, and a two-stage servo pan/chute mechanism, paired with a FastAPI review & Active Learning backend on PC.

The system classifies items locally on the Pi into four bins — **`food_organics`**, **`metal`**, **`paper`**, and **`plastic`** — holds unfamiliar or low-confidence objects on the pan instead of guessing wrong, and feeds human-reviewed captures back into lightweight replay fine-tuning.

---

## How the System Works

```text
  Item placed on top pan (servo1)
         │
         ▼
  Overhead USB cam triggers once motion settles (edge / DoG / chroma vs empty pan)
         │
         ▼
  On-Pi MobileNetV3-Large (.pt2, 4-TTA raw logits) + Energy & Margin gate
         ├── Confident ID ──▶ Sequential sort: servo1 (pan) → servo2 (lower flap) → bin
         └── OOD / Uncertain ──▶ Hold servos (OOD_HOLD / UNCERTAIN_HOLD) & alert /review UI
         │
         ▼
  Capture + logits uploaded to PC FastAPI (or queued in pending_uploads/ if offline)
         │
         ▼
  /review UI ──▶ Approve to train_ds ──▶ Replay AL fine-tune (retrain_al.py) ──▶ Approve & Pi auto-pull
```

---

## Hardware & Servo Setup

Two servos split the drop into four bins using a top pan (`servo1`) and a lower diverter flap (`servo2`):

| Class | `servo1` (GPIO 18 / `PWM0_0`) | `servo2` (GPIO 13 / `PWM0_1`) |
|---|---|---|
| `plastic` | `180°` (right) | `180°` (right) |
| `metal` | `180°` (right) | `0°` (left) |
| `paper` | `0°` (left) | `180°` (right) |
| `food_organics` | `0°` (left) | `0°` (left) |

A few practical hardware details baked into [sort_trash.py](hardware/sort_trash.py) and [calibration.json](hardware/calibration.json):

- **Kernel Hardware PWM (`pwm-2chan`):** Running `gpiozero` software PWM alongside camera capture and PyTorch CPU inference caused pulse jitter and missed return angles. Using `/sys/class/pwm/pwmchip0/pwm0` and `pwm1` (`dtoverlay=pwm-2chan,pin=18,func=2,pin2=13,func2=4`, `dtparam=audio=off`) removes PWM jitter.
- **Sequential ramped actuation:** Only one servo moves at a time (`110 deg/s` in `25 ms` steps), and detach zeroes `duty_cycle=0` for `50 ms` before `enable=0` so disabling PWM mid-frame doesn't chop a `1.5 ms` pulse into a turn-off spike.
- **Per-servo mechanical trim:** Horn spline offsets sit slightly right of horizontal at `90°`, so calibrated idle angles in [calibration.json](hardware/calibration.json) are `servo1 = 76°` and `servo2 = 85°`.
- **Hotspot-friendly networking:** Mobile hotspots often block `.local` mDNS and reassign subnet IPs. If the configured `pc_api.url` doesn't respond, [pi_capture.py](hardware/pi_capture.py) probes `/api/health` on port `8000` across the active `/24` subnet and updates its target URL automatically.

---

## Model Progression & Training Notes

Everything trains on CPU with PyTorch Lightning + MLflow tracking ([mlflow.db](mlflow.db)), exporting dynamic-batch raw-logit TorchScript/ExportedProgram (`model.pt2`, verified `<= 1e-4` parity). Held-out `val_ds` (`835`: 524 RealWaste + 297 TrashNet + 14 PiPan) and `test_ds` (`421`: 262 RealWaste + 148 TrashNet + 11 PiPan) stayed locked across `v2 → v5`:

| Version | What changed | Val Acc / F1 | Test Acc / F1 | PiPan Test (`11`) | Notes |
|---|---|---:|---:|---:|---|
| **`v2`** | 25 ep full train (`2,921` images, `46` PiPan) | `95.45%` / `95.99%` | `93.59%` / `93.97%` | `63.64%` | `46` pan photos weren't enough for white-pan lighting |
| **`v3`** | Added `960` `PanComp` (`u2net` composites on empty pan) | `94.85%` / `95.50%` | `92.87%` / `93.46%` | `72.73%` | First deployed Pi model (`101.5m` train) |
| **`v4`** | 6 ep Replay AL (`+26` PiPan → `74` total, `1,600` draws/ep) | `94.97%` / `95.61%` | `93.11%` / `93.80%` | **`81.82%`** | `14.1m` train; PiPan val hit `100%`; ECE dropped to `0.0330` |
| **`v5`** *(live)* | Replay AL (`+26` PiPan → `100` total) + `LogitNorm(0.10)` + Outlier Exposure | `94.25%` / `94.83%` | **`93.59%` / `94.18%`** | **`81.82%`** | OOD AUROC `0.7969 → 0.8502`; PiPan false-OOD `27.3% → 9.1%` |

### Why `v5` uses `LogitNorm` + Outlier Exposure

Post-hoc free energy on `v4` caught obvious OOD items, but confident closed-set predictions still slipped through on unfamiliar objects sitting on the white pan (for example a USB charger at `78.9% paper` or cardboard at `42% plastic`), while `RealWaste`-fitted 960-d Mahalanobis over-triggered on unseen Pi waste (`45.5%–63.6%` false-OOD).

In `v5` ([retrain_al.py](scripts/retrain_al.py)), each ID replay batch (`16% PiPan + 24% PanComp + 60% Base`) is paired 1:1 with an unlabeled OOD batch (`50%` `240` `PanOOD` composites onto `empty_pan_ref.jpg` + `50%` `2,250` raw images from `Cardboard`, `Textile Trash`, `Miscellaneous Trash`, `Vegetation`, and `TrashNet` `cardboard`/`trash`, holding out real Pi OOD drops for evaluation). Optimizing `LogitNorm(tau=0.10)` + Uniform KL (`0.5`) + Energy Hinge (`0.1`) softens overconfident logits, lifting RealWaste OOD AUROC to `0.8502` and cutting unseen `PiPan test` false-OOD 3×.

**Current calibrated gate (`p97`, `hold_and_notify`):** `energy_threshold = -1.7336`, `min_confidence = 0.52`, `min_margin = 0.18`. *(One known limitation: objects that look nearly identical to a waste material in RGB — like a dark metallic spiral coil — can still score low energy under logit-only OOD checks.)*

---

## Project Layout

```text
.
├── backend/
│   ├── app.py                     # FastAPI API: captures, 15-item bin tracking, alerts, AL export & retrain
│   └── review.html                # Dashboard (/review): live Pi status, OOD alerts, capture labeling, model gate
├── hardware/
│   ├── calibration.json           # Camera crop, servo pins/trims/speed, OOD thresholds, trigger settings
│   ├── empty_pan_ref.jpg          # Reference empty pan image for foreground & PanComp/PanOOD generation
│   ├── pi_capture.py              # On-Pi capture loop, 4-TTA inference, OOD gate, hotspot discovery, auto-pull
│   ├── sort_trash.py              # Sequential Hardware PWM / gpiozero servo driver + pan presence math
│   ├── wastex-capture.service     # systemd --user service for headless boot on Raspberry Pi
│   ├── pi_sorter_config.md        # Hardware & calibration notes
│   └── rpi4_pinout.png            # Pi 4 GPIO reference
├── scripts/
│   ├── prepare_dataset.py         # Grouped leakage-free train/val/test splitter
│   ├── composite_pan.py           # u2net foreground segmentation + empty-pan compositing (ID & PanOOD)
│   ├── retrain_al.py              # Replay Active Learning trainer (with optional LogitNorm + OE) & .pt2 export
│   └── calibrate_ood.py           # Post-hoc Energy/Confidence/Margin threshold calibration & PiPan checks
├── notebooks/
│   ├── train_classifier.ipynb     # Full 25-epoch training notebook
│   └── retrain_classifier.ipynb   # Domain-adaptation notebook
└── docs/
    └── WasteX_Replay_Active_Learning_Detailed_Guide.pdf
```

*(Datasets, `captures.db`, `mlflow.db`, `checkpoints/`, and exported `.pt2` models stay outside Git; large datasets are backed up via DVC to `local_backup`.)*

---

## Running It

### 1. Start the PC Backend & Review UI

Bind to `0.0.0.0` so the Raspberry Pi can reach port `8000` over Wi-Fi/hotspot:

```powershell
cd d:\CV
$env:WASTEX_CLASSES="food_organics,metal,paper,plastic"
d:\CV\venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` for live Pi telemetry, bin fill bars (`15` items/bin), OOD/uncertain hold alerts, capture review, and 1-click model approval/rollback.

### 2. Raspberry Pi Service (`/home/dhruba/trash_sorter/`)

With `loginctl enable-linger` enabled, `wastex-capture.service` starts automatically on boot:

```bash
systemctl --user status wastex-capture
tail -f /home/dhruba/trash_sorter/capture.log
```

### 3. Active Learning Retrain & OOD Calibration

From the UI, approve valid pending captures (`unknown`/OOD captures are blocked from entering 4-class training) and trigger **Run AL Replay Fine-Tune**, or run from CLI:

```powershell
# Standard replay fine-tune (~14 min CPU)
d:\CV\venv\Scripts\python.exe scripts\retrain_al.py --mode replay --epochs 6

# Replay fine-tune with LogitNorm + Outlier Exposure
d:\CV\venv\Scripts\python.exe scripts\retrain_al.py --mode replay --epochs 6 --oe-dir <oe_dir> --logitnorm-tau 0.10 --oe-weight 0.5 --energy-weight 0.1

# Recalibrate Energy + Margin gate and inspect PiPan false-OOD rate
d:\CV\venv\Scripts\python.exe scripts\calibrate_ood.py --tpr-target 0.97 --min-confidence 0.52 --min-margin 0.18 --apply
```

### 4. Inspect Experiments in MLflow

```powershell
d:\CV\venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
