# Phase 3: Pi Deployment

> **Goal:** Get both models (Phase 1 detector and Phase 2 classifier) running together in a live loop on a Raspberry Pi 5, displaying labelled boxes from the camera in real time and producing a species classification on demand.

This is where the project stops being a desktop ML exercise and starts being an embedded systems project. Most of what you do in this phase is hardware setup and performance engineering. The ML is largely fixed at this point.

---

## 1. Success Criteria

You can power on the Pi, log in, run a single command, and see:

- A fullscreen window on the attached screen showing the Pi camera feed with live SeeGreen detector boxes drawn at **>=5 fps** with smoothed labels.
- Pressing a key (or, in Phase 4, tapping a box) runs the Stage 2 classifier on the highest-confidence box and produces a top-3 species result in **<1 second**.
- Everything works in airplane mode (no internet) once the models are on disk.

---

## 2. Prerequisites

- Phase 1 model: `models/seegreen_detector_v1.pt` (or its ONNX export).
- Phase 2 model: `models/species_classifier_v1.calibrated.pt`.
- `data/species_metadata.json`.
- Hardware in hand (see BOM below).
- A Windows or macOS laptop with an SD-card reader.

---

## 3. Time Budget

1 weekend, plus a half-evening of likely debugging.

| Activity | Estimated time |
|---|---|
| Order BOM | 5 min, then wait for delivery |
| Flash and first boot | 30-60 min |
| System update + dependencies | 20-30 min |
| Camera + screen sanity check | 30-60 min |
| Copy and run baseline inference loop | 1-2 hours |
| ONNX export and benchmark | 1-2 hours |
| Threading optimisation | 2-4 hours |
| (Optional) Hailo-8L install | 2-3 hours |

---

## 4. What You'll Learn

- Pi 5 setup, headless and headed, the modern (Bookworm) way.
- The `picamera2` library and how it integrates with OpenCV.
- ONNX export, quantisation trade-offs, and how to use `onnxruntime` on ARM.
- Threading capture and inference for embedded perf.
- How to read `dmesg`, `journalctl`, and undervoltage warnings without panicking.
- The honest gap between "trained on a laptop" and "running on a Pi".

---

## 5. Vibe-Codeability: ~65%

| Step | Vibe-codeable? |
|---|---|
| Pi imaging and first boot | Yes (mostly clicks in the imager) |
| Apt installs | Yes |
| Camera and screen first-light | No (hardware reality) |
| Python env on Pi | Yes |
| Baseline inference loop | Yes |
| ONNX export | Yes |
| ONNX runtime integration | Yes (with care) |
| Threading | Yes (pattern is canonical), but you must measure |
| Hailo-8L install | No (manual hardware setup) |

The non-vibe-codeable bits are concentrated around getting the camera, the screen, and the first boot to actually behave. Budget patience there.

---

## 6. Bill of Materials

Recommended baseline (no accelerator). Roughly $130-180 total depending on retailer and screen choice.

| Part | Specifics | Approx price |
|---|---|---|
| Raspberry Pi 5 (4GB or 8GB) | 4GB is enough; 8GB if you want to also run a local LLM in Phase 4 | $60-80 |
| Pi 5 Active Cooler or case with fan | The Pi 5 throttles thermally without active cooling, especially under sustained inference | $5-15 |
| Official Pi 5 27W USB-C PSU | Do **not** reuse a Pi 4 charger; the Pi 5 will warn about undervoltage | $12 |
| microSD card 32GB+ | Class 10 / A2 if possible (e.g. SanDisk Extreme) | $10-20 |
| Pi Camera Module 3 | Autofocus, 12MP, the model with the wide-angle option works too | $25-35 |
| Camera ribbon cable | The cable that ships with v3 connects to the Pi 5's smaller CSI ports; if you have a Pi 4 ribbon cable, get a Pi-5-compatible one. Length: 200mm is comfortable | $3-8 |
| Display | Waveshare 4.3" or 5" DSI touchscreen, **or** any HDMI screen during development | $40-80 |
| HDMI / DSI cable as needed | The Pi 5 uses micro-HDMI on the host side | $5 |
| Optional: Pi AI Kit (Hailo-8L) | Add later if Phase 3 perf is unsatisfactory after optimisation | $70 |
| Optional: USB keyboard + mouse | For initial setup if you cannot SSH | borrow |

**Why Pi 5 over Pi 4:** The Pi 5 is roughly 2-3x faster on CPU and has noticeably better memory bandwidth for the camera pipeline. The price delta is small.

**Why no accelerator on day one:** The Pi 5 alone gets you to ~10-15 fps with a YOLOv8n at 320 px after the optimisations in this phase. That is enough for a smooth toy. Buy the Hailo-8L only if you want bigger models or higher fps later. The Hailo also requires its own setup which is not vibe-codeable.

---

## 7. Phase 3 Workflow Overview

```
Pi 5 hardware
    │
    ▼
[Imager] ────► flash microSD (Bookworm 64-bit, with SSH+Wi-Fi pre-configured)
    │
    ▼
First boot ──► system update ──► apt deps ──► picamera2 OK
    │
    ▼
Python venv (with --system-site-packages) ──► pip install ultralytics, onnxruntime, timm, torch
    │
    ▼
scp models from laptop ──► models/*.pt on the Pi
    │
    ▼
[Baseline] inference_pi.py runs, hits 3-6 fps on .pt
    │
    ▼
[Optimise] export to ONNX 320px, switch detector to onnxruntime ──► 8-15 fps
    │
    ▼
[Optimise] threaded capture + inference ──► +20-40% fps
    │
    ▼
[Optional] convert to NCNN or add Hailo-8L ──► 30+ fps
```

---

## 8. Step-by-Step

### Step 3.1: Flash Raspberry Pi OS

1. On your laptop, install **Raspberry Pi Imager** from <https://www.raspberrypi.com/software/>.
2. Insert the microSD card into your laptop.
3. Open Imager. Choose:
   - **Device**: Raspberry Pi 5.
   - **Operating System**: Raspberry Pi OS (64-bit), Bookworm. The "with desktop" variant is fine.
   - **Storage**: your SD card.
4. Click **Next**, then **Edit Settings** when asked. Pre-configure:
   - **Hostname**: `seegreen` (so you can `ssh seegreen.local`).
   - **Username + password**: pick something memorable, not `pi/raspberry`.
   - **Wi-Fi SSID + password**: your network.
   - **Locale + keyboard**: pick yours.
   - **Services tab**: tick **Enable SSH**, **Use password authentication**.
5. Click **Save**, **Yes** to apply settings, **Yes** to write. Wait ~5-10 min.
6. Eject SD, insert into Pi, connect camera ribbon (see 3.2 first), connect HDMI screen and keyboard (or skip both and go headless via SSH), connect PSU last.

### Step 3.2: Connect the camera

> Camera ribbon orientation is the single most common source of "camera not detected" symptoms.

1. Power **off** the Pi (do not hot-swap the camera).
2. On the Pi, find the **Camera CSI port** (the smaller one of the two FFC connectors near the USB ports; labelled `CAM/DISP 0` and `CAM/DISP 1`). Either works. Use `CAM/DISP 0`.
3. Lift the black tab on the connector gently.
4. Insert the ribbon cable with the **silver/gold contacts facing the USB ports** (i.e. away from the HDMI ports).
5. Press the tab back down.
6. On the camera module side, the contacts face the PCB / lens body.

### Step 3.3: First boot

1. Insert SD, attach screen + keyboard (or go headless).
2. Power on. Boot takes 1-2 minutes.
3. **Headless path:** from your laptop:
   ```powershell
   ssh seegreen@seegreen.local
   ```
   If `seegreen.local` does not resolve, find the Pi's IP from your router's admin page and `ssh seegreen@<ip>` instead.

### Step 3.4: System update and base dependencies

```bash
sudo apt update
sudo apt full-upgrade -y
sudo apt install -y \
    git python3-pip python3-venv \
    libcamera-apps python3-picamera2 python3-libcamera \
    libatlas-base-dev libopenblas-dev \
    libgl1 libglib2.0-0 \
    htop tmux
sudo reboot
```

After reboot, reconnect.

> **Why install picamera2 from apt rather than pip?** On Bookworm, the apt package is the path of least resistance for getting `python3-libcamera` linked correctly. We will use `--system-site-packages` in our venv to share it.

### Step 3.5: Camera first-light test

```bash
libcamera-hello -t 5000
```

A 5-second preview should appear (HDMI screen) or you should see no error and a status message (over SSH). If you see `Failed to open camera` or similar:

- Power off, re-seat the camera ribbon (orientation mistake is by far the most common cause).
- Confirm the camera connector you used: try the other CSI port if the first does not work.
- Check `dmesg | tail -50` for camera-related errors.
- If using a Pi Camera Module 3, ensure your `/boot/firmware/config.txt` has `camera_auto_detect=1` (Bookworm sets this by default).

Once `libcamera-hello` works, you can move on.

### Step 3.6: Project layout on the Pi

Clone the project repo onto the Pi (or `scp` it; either is fine):

```bash
mkdir -p ~/projects
cd ~/projects
# option A: clone if you have pushed your project to a private GitHub
git clone https://github.com/<you>/SeeGreen.git seegreen
cd seegreen

# option B: scp from laptop (run from laptop):
# scp -r "C:\Users\Victor Ehrnrooth\OneDrive - McKinsey & Company\Desktop\SeeGreen" seegreen@seegreen.local:~/projects/seegreen
```

### Step 3.7: Create Python environment on the Pi

```bash
cd ~/projects/seegreen
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install --upgrade pip
```

The `--system-site-packages` flag lets the venv see system-installed `picamera2` and `libcamera`. Without it, those imports will fail because they bind to compiled system libraries.

Install the runtime dependencies for the Pi:

```bash
pip install \
    ultralytics \
    onnx onnxruntime \
    timm \
    torch torchvision \
    pillow \
    pyyaml
```

> The `torch` install on ARM64 is large (~600 MB). It will work; just be patient.

Pin them:

```bash
pip freeze > requirements.pi.txt
```

Commit `requirements.pi.txt` separately from the laptop's `requirements.txt`; the two environments diverge.

### Step 3.8: Copy models from laptop

From the laptop, send the trained models to the Pi:

```powershell
scp models/seegreen_detector_v1.pt seegreen@seegreen.local:~/projects/seegreen/models/
scp models/species_classifier_v1.calibrated.pt seegreen@seegreen.local:~/projects/seegreen/models/
scp data/species_metadata.json seegreen@seegreen.local:~/projects/seegreen/data/
```

### Step 3.9: Baseline inference loop on the Pi

Create `src/pi/inference_pi.py`:

```python
"""Phase 3 baseline: live detection + on-keypress classification on Pi 5.

Captures from picamera2, runs the SeeGreen Stage 1 detector on every frame,
draws boxes. Press 'c' to classify the highest-confidence box with the Stage 2
classifier, press 'q' to quit.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from picamera2 import Picamera2
from torchvision import transforms
from ultralytics import YOLO


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_classifier(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = timm.create_model(
        ckpt["model_name"], pretrained=False, num_classes=len(ckpt["classes"])
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def main() -> None:
    detector = YOLO(str(MODELS_DIR / "seegreen_detector_v1.pt"))
    classifier, cls_ckpt = load_classifier(MODELS_DIR / "species_classifier_v1.calibrated.pt")
    metadata = json.loads((DATA_DIR / "species_metadata.json").read_text(encoding="utf-8"))

    classes = cls_ckpt["classes"]
    T = float(cls_ckpt.get("temperature", 1.0))
    img_size = int(cls_ckpt["img_size"])

    cls_tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    picam = Picamera2()
    config = picam.create_preview_configuration(
        main={"size": (1280, 720), "format": "RGB888"}
    )
    picam.configure(config)
    picam.start()
    time.sleep(0.5)  # let AE/AWB settle

    win = "SeeGreen"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    fps_history: deque[float] = deque(maxlen=30)
    last_t = time.perf_counter()

    try:
        while True:
            frame_rgb = picam.capture_array()
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            results = detector.predict(frame_bgr, imgsz=320, conf=0.4, verbose=False)
            r = results[0]
            annotated = r.plot()

            now = time.perf_counter()
            fps_history.append(1.0 / max(now - last_t, 1e-6))
            last_t = now
            fps = sum(fps_history) / len(fps_history)
            cv2.putText(annotated, f"{fps:5.1f} fps", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow(win, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and r.boxes is not None and len(r.boxes) > 0:
                confs = r.boxes.conf.cpu().numpy()
                idx = int(np.argmax(confs))
                xyxy = r.boxes.xyxy[idx].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy
                x1, y1 = max(0, x1), max(0, y1)
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                t0 = time.perf_counter()
                x = cls_tfm(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).unsqueeze(0)
                with torch.inference_mode():
                    logits = classifier(x) / T
                    probs = F.softmax(logits, dim=1).squeeze(0)
                top = probs.topk(3)
                t1 = time.perf_counter()
                print(f"\n--- classification (took {(t1 - t0) * 1000:.0f} ms) ---")
                for p, i in zip(top.values.tolist(), top.indices.tolist()):
                    slug = classes[i]
                    m = metadata.get(slug, {})
                    print(f"  {p:6.2%}  {m.get('common_name', slug)}  ({m.get('latin_name', '?')})")
    finally:
        picam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

Run on the Pi (with HDMI/DSI screen attached):

```bash
cd ~/projects/seegreen
source .venv/bin/activate
python src/pi/inference_pi.py
```

Expected: a fullscreen window with live boxes, ~3-6 fps. Press `c` to classify; you should see a top-3 species result printed in the terminal in 200-700 ms.

If frame rate is below 2 fps, something is off; see Common Pitfalls.

### Step 3.10: Export the detector to ONNX (faster Pi inference)

On your **laptop** (not the Pi; export needs the original training environment):

```powershell
yolo export model=models/seegreen_detector_v1.pt format=onnx imgsz=320 half=False simplify=True
```

This creates `models/seegreen_detector_v1.onnx`. Copy it to the Pi:

```powershell
scp models/seegreen_detector_v1.onnx seegreen@seegreen.local:~/projects/seegreen/models/
```

### Step 3.11: Switch the Pi loop to ONNX runtime

Create `src/pi/inference_pi_onnx.py`. The structure is the same as `inference_pi.py`, with the detection branch swapped to `onnxruntime`. Write a small `OnnxYolo` helper:

```python
"""Phase 3 ONNX path: same UX as inference_pi.py but the detector runs via onnxruntime."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn.functional as F
from picamera2 import Picamera2
from torchvision import transforms


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class OnnxYolo:
    def __init__(self, onnx_path: Path, imgsz: int = 320, conf: float = 0.4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = imgsz
        self.conf = conf

    @staticmethod
    def letterbox(img: np.ndarray, new_size: int):
        h, w = img.shape[:2]
        r = min(new_size / h, new_size / w)
        nh, nw = int(h * r), int(w * r)
        resized = cv2.resize(img, (nw, nh))
        canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
        top = (new_size - nh) // 2
        left = (new_size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def predict(self, frame_bgr: np.ndarray):
        canvas, r, left, top = self.letterbox(frame_bgr, self.imgsz)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.transpose(rgb, (2, 0, 1))[None]
        out = self.session.run(None, {self.input_name: x})[0]
        # Ultralytics ONNX export: shape (1, 4 + nc, n_boxes); transpose
        out = np.squeeze(out, 0).T
        boxes_cxcywh = out[:, :4]
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores.max(1)
        keep = conf > self.conf
        boxes = boxes_cxcywh[keep]
        cls = cls[keep]
        conf = conf[keep]
        # cxcywh in letterbox space -> xyxy in original frame
        cx, cy, w, h = boxes.T
        x1 = (cx - w / 2 - left) / r
        y1 = (cy - h / 2 - top) / r
        x2 = (cx + w / 2 - left) / r
        y2 = (cy + h / 2 - top) / r
        xyxy = np.stack([x1, y1, x2, y2], axis=1)
        return xyxy, conf, cls

    @staticmethod
    def nms(xyxy: np.ndarray, conf: np.ndarray, iou: float = 0.45) -> np.ndarray:
        if len(xyxy) == 0:
            return np.array([], dtype=int)
        x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = conf.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
            order = order[1:][ovr <= iou]
        return np.array(keep, dtype=int)


def load_classifier(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = timm.create_model(
        ckpt["model_name"], pretrained=False, num_classes=len(ckpt["classes"])
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def draw_boxes(frame: np.ndarray, xyxy: np.ndarray, conf: np.ndarray,
               cls: np.ndarray, names: list[str]) -> np.ndarray:
    out = frame.copy()
    for (x1, y1, x2, y2), c, k in zip(xyxy.astype(int), conf, cls):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{names[int(k)]} {c:.2f}"
        cv2.putText(out, label, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def main() -> None:
    coarse_names = [
        "insect", "spider", "bird", "mammal", "reptile_amphibian",
        "flower", "leaf", "fruit_or_seed", "mushroom", "bark",
    ]
    detector = OnnxYolo(MODELS_DIR / "seegreen_detector_v1.onnx", imgsz=320, conf=0.4)
    classifier, cls_ckpt = load_classifier(MODELS_DIR / "species_classifier_v1.calibrated.pt")
    metadata = json.loads((DATA_DIR / "species_metadata.json").read_text(encoding="utf-8"))
    classes = cls_ckpt["classes"]
    T = float(cls_ckpt.get("temperature", 1.0))
    img_size = int(cls_ckpt["img_size"])

    cls_tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    picam = Picamera2()
    config = picam.create_preview_configuration(
        main={"size": (1280, 720), "format": "RGB888"}
    )
    picam.configure(config)
    picam.start()
    time.sleep(0.5)

    win = "SeeGreen"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    fps_history: deque[float] = deque(maxlen=30)
    last_t = time.perf_counter()

    try:
        while True:
            frame_rgb = picam.capture_array()
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            xyxy, conf, cls = detector.predict(frame_bgr)
            keep = OnnxYolo.nms(xyxy, conf)
            xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
            annotated = draw_boxes(frame_bgr, xyxy, conf, cls, coarse_names)

            now = time.perf_counter()
            fps_history.append(1.0 / max(now - last_t, 1e-6))
            last_t = now
            fps = sum(fps_history) / len(fps_history)
            cv2.putText(annotated, f"{fps:5.1f} fps", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow(win, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and len(xyxy) > 0:
                idx = int(np.argmax(conf))
                x1, y1, x2, y2 = xyxy[idx].astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                t0 = time.perf_counter()
                x = cls_tfm(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).unsqueeze(0)
                with torch.inference_mode():
                    logits = classifier(x) / T
                    probs = F.softmax(logits, dim=1).squeeze(0)
                top = probs.topk(3)
                t1 = time.perf_counter()
                print(f"\n--- classification (took {(t1 - t0) * 1000:.0f} ms) ---")
                for p, i in zip(top.values.tolist(), top.indices.tolist()):
                    slug = classes[i]
                    m = metadata.get(slug, {})
                    print(f"  {p:6.2%}  {m.get('common_name', slug)}  ({m.get('latin_name', '?')})")
    finally:
        picam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

Run:

```bash
python src/pi/inference_pi_onnx.py
```

Expected: 8-15 fps on Pi 5 CPU at 320 px input. This is a 2-3x speedup over the `.pt` path.

> **Why so much faster?** ONNX runtime ships highly optimised ARM64 kernels (NEON SIMD) and avoids the PyTorch Python-level overhead. The model is the same; the runtime is leaner.

### Step 3.12: Threaded capture and inference

The naive loop is sequential: capture, infer, draw, sleep. Threading the capture into its own thread lets the inference always have the latest frame ready.

Create `src/pi/inference_pi_threaded.py`. Add a `CameraThread`:

```python
"""Threaded version of the Pi inference loop. Reuses OnnxYolo from the previous file."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from picamera2 import Picamera2
from torchvision import transforms

from inference_pi_onnx import OnnxYolo, draw_boxes, load_classifier  # type: ignore


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class CameraThread(threading.Thread):
    def __init__(self, picam: Picamera2):
        super().__init__(daemon=True)
        self.picam = picam
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._running = True

    def run(self) -> None:
        while self._running:
            f = self.picam.capture_array()
            with self._lock:
                self._frame = f

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._running = False


def main() -> None:
    coarse_names = [
        "insect", "spider", "bird", "mammal", "reptile_amphibian",
        "flower", "leaf", "fruit_or_seed", "mushroom", "bark",
    ]
    detector = OnnxYolo(MODELS_DIR / "seegreen_detector_v1.onnx", imgsz=320, conf=0.4)
    classifier, cls_ckpt = load_classifier(MODELS_DIR / "species_classifier_v1.calibrated.pt")
    metadata = json.loads((DATA_DIR / "species_metadata.json").read_text(encoding="utf-8"))
    classes = cls_ckpt["classes"]
    T = float(cls_ckpt.get("temperature", 1.0))
    img_size = int(cls_ckpt["img_size"])

    cls_tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    picam = Picamera2()
    config = picam.create_preview_configuration(
        main={"size": (1280, 720), "format": "RGB888"}
    )
    picam.configure(config)
    picam.start()
    time.sleep(0.5)

    cam_thread = CameraThread(picam)
    cam_thread.start()

    win = "SeeGreen"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    fps_history: deque[float] = deque(maxlen=30)
    last_t = time.perf_counter()

    try:
        while True:
            frame_rgb = cam_thread.latest()
            if frame_rgb is None:
                time.sleep(0.005)
                continue
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            xyxy, conf, cls = detector.predict(frame_bgr)
            keep = OnnxYolo.nms(xyxy, conf)
            xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
            annotated = draw_boxes(frame_bgr, xyxy, conf, cls, coarse_names)

            now = time.perf_counter()
            fps_history.append(1.0 / max(now - last_t, 1e-6))
            last_t = now
            fps = sum(fps_history) / len(fps_history)
            cv2.putText(annotated, f"{fps:5.1f} fps", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow(win, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and len(xyxy) > 0:
                idx = int(np.argmax(conf))
                x1, y1, x2, y2 = xyxy[idx].astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                x = cls_tfm(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).unsqueeze(0)
                with torch.inference_mode():
                    logits = classifier(x) / T
                    probs = F.softmax(logits, dim=1).squeeze(0)
                top = probs.topk(3)
                print()
                for p, i in zip(top.values.tolist(), top.indices.tolist()):
                    slug = classes[i]
                    m = metadata.get(slug, {})
                    print(f"  {p:6.2%}  {m.get('common_name', slug)}  ({m.get('latin_name', '?')})")
    finally:
        cam_thread.stop()
        cam_thread.join(timeout=1.0)
        picam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

Expected uplift: another 20-40% fps. If you do not see an uplift, threading is not the bottleneck; inference is. Stop tweaking threading and consider Hailo-8L or smaller `imgsz`.

### Step 3.13: Performance benchmark

Write a small `bench.py` that runs each of `inference_pi.py`, `inference_pi_onnx.py`, `inference_pi_threaded.py` for 30 seconds and prints average fps. Record the numbers in `data/PI_BENCH.md`:

```markdown
# Pi 5 (4GB) benchmark, 320px detector input

| Variant | Mean fps | p95 latency (ms) | Notes |
|---|---|---|---|
| .pt + Ultralytics | 4.5 | 280 | Baseline |
| ONNX runtime, 4 threads | 12.1 | 110 | 2.7x speedup |
| ONNX + threaded capture | 14.8 | 95 | +22% |
```

This file is part of the deliverable; it is the artefact you will use in Phase 5 to decide whether you need an accelerator.

### Step 3.14 (Optional): Hailo-8L AI Kit

Skip this section unless your numbers in 3.13 are below your bar. The AI Kit gives roughly 30-60 fps at 640 px on YOLOv8n, which is overkill for a kids' toy but pleasant.

High-level steps (will not all vibe-code):

1. Power off Pi. Install the Hailo-8L M.2 module into the Pi 5 AI Kit HAT, mount the HAT on the Pi.
2. Power on. Follow the official Pi AI Kit guide: <https://www.raspberrypi.com/documentation/computers/ai.html>.
3. Install Hailo runtime via apt (Pi-specific repo).
4. Install `hailo-rpi5-examples` to confirm the chip is detected (`hailortcli scan`).
5. Convert your `seegreen_detector_v1.onnx` to a Hailo `.hef` file using Hailo's online compiler (free) or local Hailo SDK. Their docs cover the YOLO conversion flow.
6. Replace the ONNX detector class in `inference_pi_threaded.py` with a Hailo-runtime detector class.

Budget 2-3 hours including the model conversion.

### Step 3.15: Make it autostart on boot (optional)

To go from "log in, type a command" to "power on, see SeeGreen", add a systemd service:

`~/projects/seegreen/scripts/seegreen.service`:

```
[Unit]
Description=SeeGreen live inference
After=graphical.target

[Service]
Type=simple
User=seegreen
WorkingDirectory=/home/seegreen/projects/seegreen
Environment=DISPLAY=:0
ExecStart=/home/seegreen/projects/seegreen/.venv/bin/python /home/seegreen/projects/seegreen/src/pi/inference_pi_threaded.py
Restart=on-failure

[Install]
WantedBy=graphical.target
```

Install:

```bash
sudo cp scripts/seegreen.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable seegreen.service
sudo systemctl start seegreen.service
sudo systemctl status seegreen.service
```

Defer this to after Phase 4 if you want UI polish first.

### Step 3.16: Commit

On the Pi:

```bash
git add src/pi/ requirements.pi.txt data/PI_BENCH.md scripts/
git commit -m "Phase 3: Pi 5 deployment with ONNX + threading"
git push  # if you have a remote configured
```

Tag once stable:

```bash
git tag phase-3-v1
```

---

## 9. Acceptance Tests

- [ ] Pi boots cleanly to a desktop or accepts SSH on `seegreen.local`.
- [ ] `libcamera-hello -t 5000` shows or accepts a 5-second preview without errors.
- [ ] `python src/pi/inference_pi.py` displays a fullscreen live view with detector boxes.
- [ ] FPS is at least 5 with the threaded ONNX variant.
- [ ] Pressing `c` produces a top-3 species classification in <1 second printed to terminal.
- [ ] `data/PI_BENCH.md` documents measured numbers.
- [ ] Power supply is stable (no undervoltage warnings in `dmesg`).
- [ ] Pi runs the loop in airplane mode (turn off Wi-Fi: `sudo nmcli radio wifi off`, run again).
- [ ] Phase 3 committed and tagged.

---

## 10. Common Pitfalls and Fixes

### `picamera2` import fails inside venv

You probably forgot `--system-site-packages`. Recreate the venv:

```bash
deactivate
rm -rf .venv
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.pi.txt
```

### "WARNING undervoltage detected" appears in `dmesg`

You are using a Pi 4 charger or low-quality USB-C cable. Get the official 27W PSU. Pi 5 throttles aggressively under undervoltage and your fps tanks accordingly.

### Camera not detected (`libcamera-hello` fails)

- Re-seat the ribbon cable, contacts pointing the right way (toward the USB ports).
- Try the other CSI port.
- `dmesg | tail -30` will usually show the actual error. Common: "no cameras detected" means the cable is not seated.

### FPS is below 2 even with ONNX runtime

- Confirm `intra_op_num_threads=4` is set on the ONNX session.
- Confirm `imgsz=320`, not 640.
- Confirm thermal throttling is not happening: `vcgencmd measure_temp` should show <80 C.
- Confirm the camera is feeding RGB888, not 4K YUV; the format setting in `create_preview_configuration` matters.
- Try `numpy` thread count: `export OPENBLAS_NUM_THREADS=1` before running. Counterintuitive, but OpenBLAS competing with ONNX threads can hurt.

### `cv2.imshow` fails over SSH

You need a display server. Two options:

- Run physically on the Pi with a screen attached (recommended for SeeGreen).
- Enable X forwarding: `ssh -X seegreen@seegreen.local`. Slow but works for debugging.

### Random crashes after a few minutes

Likely thermal. Add active cooling (fan-cooled case). The Pi 5 will downclock and eventually crash with a fan-less case under sustained inference.

### ONNX export shape error during letterbox math

Different YOLO versions have slightly different ONNX output shapes (some `(1, 4+nc, n)`, some `(1, n, 4+nc)`). The code above handles `(1, 4+nc, n)`. If your output is the other shape, swap the `np.squeeze` and transpose accordingly. Print `out.shape` once to confirm.

### `torch` install on Pi takes forever

Yes, it does. ARM wheels are large. Use `pip install torch --index-url https://download.pytorch.org/whl/cpu` if you want to be explicit about CPU-only.

### "qt.qpa.plugin: Could not find the Qt platform plugin xcb"

OpenCV's GUI on the Pi sometimes needs:

```bash
sudo apt install -y libxcb-xinerama0 libxcb-cursor0
```

---

## 11. Definition of Done

When all acceptance tests pass and the threaded ONNX variant runs at >=5 fps with a working classify-on-keypress flow, Phase 3 is done. Move to Phase 4 to put a real UX on it.

---

## 12. What's Next

Phase 4 turns this functional-but-utilitarian loop into a kids'-toy UX: touch input, species cards, smoothing, polish, and (optionally) a local narrative LLM. Phase 4 reuses `OnnxYolo`, `CameraThread`, and the classifier loading logic from this phase verbatim; it only changes the input handling and what is drawn on screen.
