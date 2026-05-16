# Phase 0: Local Development Environment

> **Goal:** Get a working YOLO inference pipeline running on your laptop with a webcam, before any Pi hardware is involved.

This phase exists to confirm the toolchain works end-to-end on your Windows machine and to build muscle memory with the Ultralytics API. Nothing in later phases is novel relative to what you do here; everything is a generalisation of this loop.

---

## 1. Success Criteria

You can run a single command and see a live webcam window with YOLO bounding boxes drawn on you in real time, at >10 fps, with an FPS counter visible. Pressing `q` exits cleanly. The script is committed to git.

If all of the above holds, Phase 0 is done. Move to Phase 1.

---

## 2. Prerequisites

- Windows 10 or 11.
- A working webcam (built-in laptop camera is fine).
- Internet connection (for installs and the first model download).
- ~2 hours of focused time, including any install hiccups.

You do **not** need a GPU for this phase. CPU inference with `yolov8n.pt` runs at 15-30 fps on any modern laptop.

---

## 3. Time Budget

One evening. Realistic breakdown:

| Step | Estimated time |
|---|---|
| Install Python and Git | 15 min |
| Create project structure and venv | 10 min |
| Install dependencies | 10 min |
| Write the script | 15 min |
| Run, troubleshoot camera | 30-60 min |
| Sanity-check with phone photos | 15 min |

---

## 4. What You'll Learn

- The Ultralytics `YOLO` Python API and how `model.predict()` returns `Results`.
- The shape of a detection result (boxes, classes, confidences, segmentation masks).
- How to draw detection overlays with OpenCV and display a live preview.
- That CPU inference is faster than you expected.

---

## 5. Vibe-Codeability: ~95%

This whole phase is one-shot for any modern coding assistant. Vibe through it. The only manual reading required is the script itself, and that is done at the end as a "did I understand what got written" check.

---

## 6. Project Structure (What This Phase Creates)

```
SeeGreen/
├── Documentation/         (already exists)
├── src/
│   └── webcam_detect.py   (NEW, this phase)
├── models/                (NEW, will hold .pt and exported weights)
├── data/                  (NEW, will hold dataset stubs in later phases)
├── notebooks/             (NEW, optional)
├── .gitignore             (NEW)
├── requirements.txt       (NEW)
└── pyproject.toml         (optional, if you choose uv)
```

---

## 7. Step-by-Step

> All commands are PowerShell on Windows unless otherwise noted. Paths use forward slashes for portability where possible.

### Step 0.1: Install Python 3.11

Open PowerShell as your normal user (not admin) and check:

```powershell
python --version
```

If this prints `Python 3.11.x` or `Python 3.12.x`, skip to Step 0.2.

If not installed, or older than 3.10, install Python 3.11 from <https://www.python.org/downloads/release/python-3119/>. During the installer:

1. Tick **"Add python.exe to PATH"** at the bottom of the first screen.
2. Choose **"Install Now"** (default options are fine).
3. Reopen PowerShell after the installer finishes so PATH refreshes.

Verify:

```powershell
python --version
pip --version
```

### Step 0.2: Install Git (if missing)

```powershell
git --version
```

If not present, install from <https://git-scm.com/download/win> with default options.

### Step 0.3: Initialise the project directory

The project root already exists at `C:\Users\Victor Ehrnrooth\OneDrive - McKinsey & Company\Desktop\SeeGreen` and is already a git repo. Confirm:

```powershell
cd "$env:USERPROFILE\OneDrive - McKinsey & Company\Desktop\SeeGreen"
git status
```

Create the working subdirectories:

```powershell
New-Item -ItemType Directory -Path src, models, data, notebooks -Force | Out-Null
```

### Step 0.4: Create a `.gitignore`

Create `.gitignore` at the project root with at least the following content:

```gitignore
# Python
__pycache__/
*.pyc
*.pyo
.venv/
venv/
env/
*.egg-info/

# Data and models (large; do not commit)
data/raw/
data/processed/
data/cache/
models/*.pt
models/*.onnx
models/*.tflite
models/*.ncnn/
runs/

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db

# Notebook checkpoints
.ipynb_checkpoints/
```

The deliberate exclusions here matter: model weights and datasets are large binary files that should never be committed. We will track them out-of-band.

### Step 0.5: Create a virtual environment

You have two options. Pick one and stick with it across phases.

**Option A: stdlib `venv` (zero-extra-tooling)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation fails with an execution policy error, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Then re-run the activation command.

**Option B: `uv` (faster, recommended if you do not mind one extra install)**

```powershell
pip install --user uv
uv venv .venv
.\.venv\Scripts\Activate.ps1
```

Confirm activation: your prompt should now be prefixed with `(.venv)` and `where python` should show a path inside `.venv\Scripts\`.

### Step 0.6: Install dependencies

```powershell
pip install --upgrade pip
pip install ultralytics opencv-python
```

This pulls in PyTorch (CPU build), Ultralytics, OpenCV, and a long tail of supporting libraries. Expect a 1-2 GB install.

Verify imports:

```powershell
python -c "import ultralytics, cv2; print(ultralytics.__version__, cv2.__version__)"
```

You should see version strings printed with no errors.

### Step 0.7: Pin the dependency set

Generate a `requirements.txt` so the environment is reproducible:

```powershell
pip freeze > requirements.txt
```

Commit it.

### Step 0.8: Write `src/webcam_detect.py`

Create `src/webcam_detect.py` with the following content exactly:

```python
"""
SeeGreen Phase 0: Webcam YOLO sanity check.

Opens the default webcam, runs a pretrained YOLOv8n model on each frame,
draws bounding boxes with class labels and confidence, and shows a live
preview window. Press 'q' to quit.
"""

from __future__ import annotations

import time

import cv2
from ultralytics import YOLO


def open_webcam(preferred_index: int = 0) -> cv2.VideoCapture:
    """Open a webcam, falling back across common Windows backends and indices."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        for index in (preferred_index, 1, 2):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return cap
            cap.release()
    raise RuntimeError(
        "Could not open any webcam. Check Windows camera privacy settings "
        "(Settings -> Privacy & security -> Camera) and that no other app "
        "is currently using the camera."
    )


def main() -> None:
    model = YOLO("yolov8n.pt")
    cap = open_webcam()

    fps_alpha = 0.9
    smoothed_fps = 0.0
    last_t = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(frame, conf=0.4, verbose=False)
            annotated = results[0].plot()

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_t, 1e-6)
            last_t = now
            smoothed_fps = fps_alpha * smoothed_fps + (1 - fps_alpha) * inst_fps
            cv2.putText(
                annotated,
                f"{smoothed_fps:5.1f} fps",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("SeeGreen Phase 0", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

### Step 0.9: First run

```powershell
python src/webcam_detect.py
```

On first run, Ultralytics will download `yolov8n.pt` (~6 MB) to the working directory. This is normal. A window labelled "SeeGreen Phase 0" should appear with your webcam feed and any detected objects boxed.

Quit with `q`.

### Step 0.10: Sanity-check with nature photos

The COCO-pretrained `yolov8n.pt` knows 80 generic classes (`person`, `bird`, `cat`, `dog`, etc.) and **does not** know plant or insect species. That is the whole reason Phase 1 exists. To sanity-check the loop is working, take your phone, open Google Images, search for "bird", "dog", "potted plant" and hold the phone up to your laptop webcam. You should see boxes appear.

This is the moment to internalise: Phase 0 proves the *pipeline* works. The *knowledge* about nature comes from the model trained in Phase 1.

### Step 0.11: Commit

```powershell
git add .
git commit -m "Phase 0: laptop dev env + webcam YOLO sanity check"
```

---

## 8. Acceptance Tests

Run through this checklist before declaring Phase 0 done.

- [ ] `python --version` shows 3.11.x or 3.12.x.
- [ ] Virtual environment is activated (`(.venv)` in prompt).
- [ ] `pip list` includes `ultralytics`, `opencv-python`, `torch`, `numpy`.
- [ ] `requirements.txt` exists and is committed.
- [ ] `python src/webcam_detect.py` opens a window without crashing.
- [ ] FPS counter shows >10 fps.
- [ ] Holding a phone showing a photo of a person/dog/bird up to the webcam produces a labelled box on screen.
- [ ] `q` exits the script cleanly with no orphaned camera handle (re-running immediately works).
- [ ] All Phase 0 files are committed to git.

---

## 9. Common Pitfalls and Fixes

### "Could not open webcam"

- Windows privacy settings may block camera access for desktop Python apps. Open **Settings -> Privacy & security -> Camera** and ensure "Let desktop apps access your camera" is on.
- Another app (Teams, Zoom, Slack, browser tab) may already hold the camera. Close them.
- The script tries `CAP_DSHOW`, `CAP_MSMF`, and `CAP_ANY` across indices 0/1/2 automatically. If all fail, your camera driver may not be working at all; test the camera in the built-in **Camera** app.

### Activation fails with execution policy error

PowerShell blocks unsigned scripts by default. Fix once with:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### `pip install` is extremely slow

PyTorch wheels are large (~300 MB CPU, more for GPU). On flaky networks the download can stall. Re-run the install; pip resumes partial downloads.

### Window appears but is black

- Some external webcams need a few seconds of warm-up. Wait 5 seconds.
- Try changing the resolution call to `cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)` and 480 height.

### "torch is using CPU" warning

Expected. CPU is fine for this phase. We will not introduce GPU until Phase 1 (training).

### FPS is much lower than 10

- Are you running on battery in Windows "Best Power Efficiency" mode? Switch to "Balanced" or "Best Performance".
- Are you on a very old laptop CPU? Try `imgsz=320` by changing the predict call to `model.predict(frame, conf=0.4, imgsz=320, verbose=False)`.

### `yolov8n.pt` fails to download

- Check `https://github.com/ultralytics/assets/releases` is reachable.
- Corporate proxy may need `HTTP_PROXY` / `HTTPS_PROXY` env vars set before running.

---

## 10. Definition of Done

Phase 0 is complete when all acceptance tests pass and the work is committed. Open `Documentation/PHASE_1_coarse_detector.md` next.

---

## 11. What's Next

Phase 1 builds the **Stage 1 coarse detector** that will replace `yolov8n.pt` (which knows COCO's 80 classes) with a custom detector that knows our 10 nature classes. The script you wrote in this phase will be re-used almost verbatim, with two changes: a different model file and a different display title. Everything else is the same.

This is the deliberate design of the project: each phase is incremental over the previous one, and you should never feel like you are throwing work away.
