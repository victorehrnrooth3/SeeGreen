# Phase 1 Training Path

> Auto-generated on 2026-05-10 after a `torch.cuda.is_available()` probe on this machine.
> Verdict: **CPU-only on this laptop.** Train on the RTX 3070 laptop (primary) or Colab (fallback).

## This machine (the one you're reading on)

```
torch:           2.11.0+cpu
cuda_available:  False
cuda_device:     none
```

**Do not train here.** YOLOv8n on CPU for 80 epochs on the merged dataset will take overnight or longer and is not the recommended path. Use this laptop for: dataset assembly, label spot-check, error-analysis notebook, webcam inference test.

---

## Primary path: RTX 3070 laptop

### Why it works
- 8 GB VRAM is more than enough for `yolov8n` at `imgsz=640, batch=16`. Drop to `batch=8` only if OOM (more likely if you ever try `yolov8s`).
- Expected wall-clock for 80 epochs: **~45-90 minutes**, comfortably between the doc's RTX 3060 (1-3 h) and RTX 3080+ (45-90 min) reference points.
- No need for Colab. The 3070 also handles Phase 2 (the classifier is lighter still).

### Setup steps on the 3070 laptop (in this order)

1. **Move the project to the 3070 laptop.** Either copy this folder over, or check it out from git on that machine.
2. **Resolve OneDrive sync** (see warning below) before downloading any datasets.
3. **Verify NVIDIA driver.** `nvidia-smi` from PowerShell should show your driver and the 3070. Driver should be reasonably recent (NVIDIA 535-series or newer is safe).
4. **Recreate the venv with the CUDA-enabled PyTorch wheel.** The wheel pinned in `requirements.txt` here is the CPU build; on the 3070 install the CUDA build instead:
   ```powershell
   # In a fresh venv on the 3070 laptop:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   pip uninstall -y torch torchvision
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```
5. **Verify CUDA visible to PyTorch.**
   ```powershell
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   # Expected: True NVIDIA GeForce RTX 3070 ...
   ```
6. **Train.**
   ```powershell
   yolo detect train cfg=configs/train_v1.yaml
   ```
   Output goes to `runs/detect/seegreen_v1/weights/best.pt`. Copy to `models/seegreen_detector_v1.pt` per the phase doc.

### If `cu121` wheels are too new for your driver
Older driver -> use `cu118` instead (`--index-url https://download.pytorch.org/whl/cu118`). PyTorch 2.x supports both. Check the matrix at https://pytorch.org/get-started/locally/ if anything errors.

---

## Fallback path: Google Colab (free T4)

Use only if the 3070 laptop is unavailable.

- Notebook: [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)
- Free T4 wall-clock for 80 epochs: ~2-4 hours.
- You'll need to zip `data/processed/seegreen_v1/` and upload it to your Drive at `MyDrive/seegreen/seegreen_v1.zip` before opening the notebook.
- Free tier disconnects after ~12 h of cumulative use. Fine for one or two `yolov8n` runs.

---

## OneDrive sync warning (READ THIS BEFORE DOWNLOADING DATASETS)

This project lives at:
```
C:\Users\<you>\OneDrive - McKinsey & Company\Desktop\SeeGreen\
```

Anything you create under this folder syncs to OneDrive automatically. Phase 1 will materialise **10-30 GB** of dataset images under `data/raw/` and `data/processed/`. If left to default sync, this will:

- Slow your machine to a crawl while OneDrive uploads thousands of small files.
- Eat your OneDrive storage quota.
- Be totally pointless because both directories are gitignored and you can re-download from Roboflow at any time.

Pick **one** of the following before running `tools/fetch_datasets.py`:

### Option A: Selective sync exclusion (simplest)

In OneDrive's settings (right-click the cloud tray icon -> Settings -> Account -> Choose folders, OR use the file-status menu in Explorer), mark these as "Free up space" / "Online-only" *before* they exist:

- `data/raw/`
- `data/processed/`

OneDrive will create placeholders that *do not* take local space and *do not* upload. Caveat: this Office-365 / business OneDrive may not honour selective sync for Files-On-Demand the same way as personal accounts. If it doesn't, use Option B.

### Option B: Symlink data dirs to a non-OneDrive location (most reliable)

Run from an elevated PowerShell **once**, on the laptop where you'll train:

```powershell
# 1. Create a non-synced location:
New-Item -ItemType Directory -Path "C:\seegreen_data\raw" -Force | Out-Null
New-Item -ItemType Directory -Path "C:\seegreen_data\processed" -Force | Out-Null

# 2. Remove the (empty) project-local dirs:
Remove-Item -Recurse -Force "data\raw"
Remove-Item -Recurse -Force "data\processed"

# 3. Create directory junctions in their place:
cmd /c mklink /J "data\raw" "C:\seegreen_data\raw"
cmd /c mklink /J "data\processed" "C:\seegreen_data\processed"
```

After this, anything written to `data/raw/` and `data/processed/` lives under `C:\seegreen_data\` and never enters OneDrive's sync scope. The Python tooling sees no difference.

### Option C: Move the whole project off OneDrive

If you don't need this folder synced at all, move it to e.g. `C:\dev\SeeGreen` and reopen there. Cleanest, but loses cross-device sync of your code.

---

## Summary

| Machine | Verdict | What to do here |
|---|---|---|
| This laptop (CPU) | Don't train here | Dataset assembly, spot-check, error analysis, webcam test |
| RTX 3070 laptop | **Primary training** | Reinstall venv with `cu121` PyTorch, train, copy `best.pt` back |
| Colab T4 | Fallback only | Use the prebuilt notebook if the 3070 is unavailable |

Once `models/seegreen_detector_v1.pt` exists (regardless of where it came from), `python src/webcam_seegreen.py` will load it on any machine with a webcam.
