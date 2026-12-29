# Raspberry Pi 4 Trash Sorter — Calibrated Setup & Reference

## 1. Pi & Network Access
- **User:** `dhruba`
- **Project directory (Pi):** `/home/dhruba/trash_sorter/`
- **Python venv:** `/home/dhruba/trash_sorter/venv/bin/python` (created with `--system-site-packages`)
- **Wi-Fi profiles (`nmcli`):**
  - `One` (mobile hotspot, `autoconnect-priority 100` — use this for direct PC ↔ Pi SSH, since home router `Bari` has client isolation)
  - `Bari` (home Wi-Fi — works with Raspberry Pi Connect)
- **Thermal / Power health check:** `vcgencmd get_throttled` → verified `throttled=0x0`

## 2. Camera & Framing (`A4Tech PK-825P 720P`, `/dev/video0`)
- **Pan size:** `26.5 × 28.5 cm` (camera wide `1280 px` axis aligned along `28.5 cm`)
- **Capture settings:** `MJPG`, `1280×720`, `power_line_frequency=1` (`50 Hz`), warmup frames
- **Critical `1:1` crop window:** **`x = 160..880`, `y = 0..720` (`720×720`)**
  - Matches `1:1` training aspect ratio and trims off dark outer edges of the pan.

## 3. Model & Preprocessing (Pending 4-Class Training)
- **Model file:** `/home/dhruba/trash_sorter/model.pt2` *(to be exported after fresh 4-class training)*
- **Transforms:** `Resize((224, 224))` → `ToTensor()` → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`

## 4. Servo Wiring & Calibration
- **Servo 1:** Signal **Physical Pin 12** (`GPIO 18`) | Calibrated flat neutral = **`90°`**
- **Servo 2:** Signal **Physical Pin 33** (`GPIO 13`) | Neutral = **`90°`**
- **PWM config:** `min_angle=0`, `max_angle=180`, `min_pulse_width=0.0006`, `max_pulse_width=0.0024`, `frame_width=0.020` (`50 Hz`)
- **Power & Ground:**
  - Common GND across Pi (`Pin 6` / `Pin 34`), both servos, and external supply `-`.
  - MG996R operating range: `4.8V–7.2V` (sweet spot `5.0V–6.0V`; never connect 2S Li-ion `8.4V` directly).
  - Unplug external `+` power (or switch off) when idle so servos don't drain the battery.
- **Anti-glitch rule:** Keep signal wires connected to Pi with Pi powered ON before connecting servo `+` power, and clamp idle servo pins hard LOW (`pinctrl set 13 op dl` / `pinctrl set 18 op dl`) so pins don't float.

## 5. Core Runtime Files (`/home/dhruba/trash_sorter/`)
- `calibration.json` — servo calibration, `720×720` crop coordinates (`160..880`), and pending 4-class bin/model config
- `sort_trash.py` — automated sorter runtime
