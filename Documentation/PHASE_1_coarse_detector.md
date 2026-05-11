# Phase 1: Stage 1 Coarse Detector

> **Goal:** Train a YOLOv8-nano-class detector that recognises the 9 coarse SeeGreen classes well enough to drive a live viewfinder.

This is the largest and most important phase. Phase 1 is where the project earns its educational keep. The vibe-codeable share is roughly 40%; the remaining 60% is dataset judgment and failure-mode diagnosis, both of which require you in the loop.

Read this whole doc once before starting. It is sequenced so each section produces an artefact the next one needs.

---

## 1. Success Criteria

You have a model file `models/seegreen_detector_v1.pt` that, on a held-out validation set, achieves:

- **mAP50 >= 0.55** averaged across the 9 classes,
- **per-class recall >= 0.40** for at least 7 of the 9 classes (no class is left for dead),

and that, on at least one informal "real walk" test (point your laptop webcam at 10-20 nature scenes from your phone or step outside), produces visibly correct boxes more often than not.

These bars are deliberately modest. You can blow past them later; what matters here is that the loop closes.

---

## 2. Prerequisites

- Phase 0 complete (you have a working venv, Ultralytics installed, and `webcam_detect.py` runs).
- A free **Roboflow** account: <https://app.roboflow.com/>.
- Either a local NVIDIA GPU (any RTX-class card with >=6 GB VRAM is plenty) **or** a free **Google Colab** account (T4 GPU, plenty for `yolov8n`). CPU-only training is technically possible but tedious.
- ~50 GB free disk for raw and processed datasets.

---

## 3. Time Budget

2-3 weekends. Realistic breakdown:

| Activity | Estimated time |
|---|---|
| Class taxonomy decision (1.4) | 30 min |
| Dataset discovery on Roboflow (1.5) | 2-4 hours |
| Forking and downloading datasets (1.6) | 1-2 hours |
| Writing and running the merge script (1.7) | 2-4 hours |
| Manual label spot-check (1.8) | 1-3 hours |
| First training run (1.9) | 1-3 hours of clock time |
| Evaluation and error analysis (1.10) | 3-6 hours |
| Iteration loop (1.11) | The rest of the weekend(s) |

The dataset section is the time sink. Plan for it.

---

## 4. What You'll Learn

This is the phase that will actually teach you ML on real data. By the end you will have:

- A real opinion about how dirty public datasets actually are.
- Hands-on experience reconciling label schemas across sources.
- The ability to read a confusion matrix and a precision/recall curve and form a hypothesis.
- A working diagnostic loop: hypothesis -> small experiment -> measurement -> next hypothesis.
- Comfort with the Ultralytics CLI and YAML config format.

This phase is where prior classroom ML mostly does not prepare you, because real data is dirty in ways toy data is not.

---

## 5. Vibe-Codeability: ~40%

| Step | Vibe-codeable? |
|---|---|
| Class taxonomy decision | No (judgment call) |
| Dataset discovery | No (eyeball quality) |
| Dataset download glue | Yes |
| Merge script | Mostly yes; the *class map* is yours |
| Manual label spot-check | No |
| Training command | Yes |
| Reading metrics | No (the whole point) |
| Error analysis | Partly: AI suggests, you decide |
| Iteration | Mostly no |

The cross-cutting rule from the overall plan applies hardest here: **vibe the boilerplate, read every line that touches your data.**

---

## 6. Phase 1 Workflow Overview

```
[Roboflow Universe]                                                     
       │ fork + download                                                
       ▼                                                                
data/raw/<source_name>/  ──┐                                            
data/raw/<source_name>/  ──┼─►  merge_datasets.py  ──►  data/processed/seegreen_v1/
data/raw/<source_name>/  ──┘                                  │         
                                                              ▼         
                                                 yolo detect train ...  
                                                              │         
                                                              ▼         
                                              models/seegreen_detector_v1.pt
                                                              │         
                                                              ▼         
                                                    error_analysis.ipynb
                                                              │         
                                                              ▼         
                                                          (iterate)     
```

---

## 7. Step-by-Step

### Step 1.1: Define the class taxonomy

Open `data/CLASSES.md` (create the file) and write down your final coarse class list. The recommended starting set is exactly 9 classes:

```
0. bug                 # all arthropods: insects (six-legged) + arachnids (eight-legged)
1. bird                # any avian
2. mammal              # any non-avian non-reptile vertebrate (excl. humans)
3. reptile_amphibian   # snakes, lizards, frogs, toads, salamanders
4. flower              # blooms, anything visually flowery
5. leaf                # any single recognisable leaf (not a whole tree)
6. fruit_or_seed       # berries, acorns, seeds, cones
7. mushroom            # fungi visible above ground
8. bark                # tree bark close-up texture
```

Write a one-line *intent* under each class, including what is OUT of scope, e.g.:

> `bug`: any clearly visible six- or eight-legged arthropod. Caterpillars are IN. Spiders and harvestmen are IN (no separate class). Worms are OUT (no class for now). Mites/ticks are OUT (too small).

Also create a `data/CLASS_INTENT.md` (or extend `CLASSES.md`) with explicit out-of-scope notes:

- Humans: never label, even in the background.
- Domestic dogs/cats: not labeled (they are not the project focus, even if tempting).
- Whole trees from far away: not labelled. `bark` is for close-ups.

This file is for you. You will reread it when reconciling labels and again when triaging failures.

> **Why 9 and not 30?** Coarse detection is a much easier learning problem than fine detection. With 9 well-separated classes the model converges in 50-100 epochs on small data. With 30 you need much more data to keep recall up. We will revisit class count after Phase 5 walks.
>
> **Why merge `insect` and `spider` into `bug`?** Public datasets do not respect the insect/spider boundary cleanly (e.g. the pinned `roboflow-100/insects-mytwu` dataset literally has a class called `red spider` that is actually a mite). Stage 2 — where species-level distinctions actually matter — does not consult the coarse class. See `CHANGELOG.md` for the full rationale.

### Step 1.2: Set up Roboflow

1. Create a free account at <https://app.roboflow.com/>.
2. Create a workspace (any name; "seegreen-personal" is fine).
3. Note your **API key** under Workspace Settings -> Roboflow API. Save it in a local `.env` (do not commit) like:

```env
ROBOFLOW_API_KEY=xxxx_your_key_xxxx
```

4. Add `.env` to `.gitignore` if not already there.

### Step 1.3: Decide on training environment

Pick one. You can switch later but stick with one for the first run.

- **Option A: Local NVIDIA GPU.** Install the CUDA-enabled PyTorch into your venv:
  ```powershell
  pip uninstall -y torch torchvision
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```
  Verify CUDA is available:
  ```powershell
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
  ```
- **Option B: Google Colab.** Free T4 GPU, no install. You will need to upload your processed dataset (zipped) to Google Drive and mount it from the Colab notebook. Colab's free tier disconnects after ~12 hours of use; that is fine for `yolov8n`.

### Step 1.4: Install Phase 1 dependencies

In your activated venv:

```powershell
pip install roboflow pyyaml tqdm pillow matplotlib pandas seaborn
pip freeze > requirements.txt
```

### Step 1.5: Discover source datasets on Roboflow Universe

Go to <https://universe.roboflow.com/> and search. For each coarse class you want to populate, search for terms like:

- `insect detection`, `insects yolo`, `bee detection`, `butterfly detection` — all map to `bug`
- `spider detection`, `arachnid yolo` — also map to `bug` (Universe's own catalogue still tags these separately, but in our taxonomy they collapse)
- `bird detection`, `garden birds`, `wild birds`
- `flower detection`, `flower yolo`
- `mushroom detection`
- `tree bark detection` (this one is sparse; you may need to settle for less data here)
- `mammal detection`, `wildlife detection`

For each candidate dataset, eyeball it before forking:

1. Open a few sample images. Are they real photos (good) or stock/clip art (bad)?
2. Look at the class list. Is it consistent? Are labels reasonable?
3. Check the count: aim for at least 200 images per class you want to populate.
4. Check the licence. CC-BY, CC0, MIT, Apache are fine. Anything labelled "private" or with restrictive non-commercial clauses, skip if unsure.

Aim for **3-6 source datasets** total. Keep notes in `data/SOURCES.md`:

```markdown
# Phase 1 Source Datasets

| Roboflow URL | Workspace/project | Version | Classes (raw) | Coarse mapping | Image count | Licence |
|---|---|---|---|---|---|---|
| https://universe.roboflow.com/... | foo/insects-x | v3 | bee, butterfly, ... | -> bug | 1240 | CC-BY 4.0 |
| ... | ... | ... | ... | ... | ... | ... |
```

This file is part of the deliverable. It exists so you (and a future AI agent) can reproduce the dataset assembly.

### Step 1.6: Fork and download source datasets

For each chosen dataset:

1. Click **Fork Dataset** in Universe to copy it into your workspace.
2. In your workspace, open the dataset, click **Versions**, and use the latest available version (or generate a new one with default augmentations off; we will add our own later).
3. Click **Download Dataset -> YOLOv8 -> Show download code**. Roboflow gives you a Python snippet that looks like:

   ```python
   from roboflow import Roboflow
   rf = Roboflow(api_key="...")
   project = rf.workspace("your-workspace").project("project-slug")
   dataset = project.version(1).download("yolov8")
   ```

4. Adapt it into a single download script `tools/fetch_datasets.py`:

```python
"""Download all Phase 1 source datasets from Roboflow into data/raw/."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()
api_key = os.environ["ROBOFLOW_API_KEY"]
rf = Roboflow(api_key=api_key)

RAW_ROOT = Path("data/raw")
RAW_ROOT.mkdir(parents=True, exist_ok=True)

SOURCES = [
    # Fill in tuples of (workspace, project_slug, version, local_dir_name)
    # ("your-workspace", "insects-foo", 3, "insects_foo"),
    # ("your-workspace", "garden-birds", 2, "garden_birds"),
    # ...
]

for workspace, project, version, name in SOURCES:
    out = RAW_ROOT / name
    if out.exists():
        print(f"skip {name}, already downloaded")
        continue
    print(f"downloading {workspace}/{project} v{version} -> {out}")
    proj = rf.workspace(workspace).project(project)
    proj.version(version).download("yolov8", location=str(out))
```

Install `python-dotenv` if not already:

```powershell
pip install python-dotenv
```

Run it:

```powershell
python tools/fetch_datasets.py
```

You should now have `data/raw/<source_name>/` directories with `data.yaml`, `train/images/`, `train/labels/`, `valid/images/`, `valid/labels/`.

### Step 1.7: Write the merge config

Create `tools/merge_config.yaml`. For each source dataset, you write a `class_map` from its raw label names to your target class names.

```yaml
output_root: data/processed/seegreen_v1
target_classes:
  - bug
  - bird
  - mammal
  - reptile_amphibian
  - flower
  - leaf
  - fruit_or_seed
  - mushroom
  - bark
sources:
  - name: insects_foo
    path: data/raw/insects_foo
    class_map:
      bee: bug
      butterfly: bug
      beetle: bug
      ant: bug
      ladybug: bug
      moth: bug
      wasp: bug
      dragonfly: bug
      fly: bug
      mosquito: bug
      grasshopper: bug
      caterpillar: bug
  - name: garden_birds
    path: data/raw/garden_birds
    class_map:
      bird: bird
      sparrow: bird
      robin: bird
      blue_tit: bird
      great_tit: bird
      crow: bird
  - name: flowers_dataset
    path: data/raw/flowers_dataset
    class_map:
      flower: flower
      rose: flower
      daisy: flower
      tulip: flower
      sunflower: flower
  - name: spiders_dataset
    path: data/raw/spiders_dataset
    class_map:
      spider: bug
      tarantula: bug
      jumping_spider: bug
      garden_spider: bug
  - name: mushrooms_dataset
    path: data/raw/mushrooms_dataset
    class_map:
      mushroom: mushroom
      fungus: mushroom
```

Important rules of the road:

- **Anything you do not list in `class_map` is dropped.** Use this to filter out classes that do not fit (e.g. `human`, `dog`, `pet_carrier`).
- **You can map multiple raw classes to the same target.** That is the point.
- **You cannot map one raw class to multiple targets.** If a raw class is genuinely ambiguous, do not include it; manual relabelling is the alternative.
- **Be conservative.** It is fine to throw away images. It is not fine to introduce noise.

### Step 1.8: Write the merge script

Create `tools/merge_datasets.py`:

```python
"""Merge multiple YOLO-format datasets into a single combined dataset.

Each source is expected to be in standard YOLO format under its `path`:

    <path>/
        data.yaml
        train/images/
        train/labels/
        valid/images/
        valid/labels/

Class IDs in label files are remapped according to per-source class_map.
Images whose remapped label file would be empty are dropped.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


def load_source_classes(path: Path) -> list[str]:
    """Read the class list from a YOLO data.yaml in either dict or list form."""
    cfg = yaml.safe_load((path / "data.yaml").read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def remap_label_file(
    src: Path,
    dst: Path,
    src_classes: list[str],
    class_map: dict[str, str],
    target_classes: list[str],
) -> bool:
    """Write a remapped label file. Returns True if any labels were written."""
    target_index = {name: i for i, name in enumerate(target_classes)}
    out_lines: list[str] = []
    with src.open("r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                continue
            if cls_id < 0 or cls_id >= len(src_classes):
                continue
            src_name = src_classes[cls_id]
            target_name = class_map.get(src_name)
            if target_name is None or target_name not in target_index:
                continue
            new_id = target_index[target_name]
            out_lines.append(" ".join([str(new_id)] + parts[1:]))
    if not out_lines:
        return False
    dst.write_text("\n".join(out_lines) + "\n")
    return True


def merge(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    out_root = Path(cfg["output_root"])
    target_classes = list(cfg["target_classes"])

    for split in ("train", "valid"):
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "labels").mkdir(parents=True, exist_ok=True)

    counts = {c: 0 for c in target_classes}
    total_images = 0
    file_counter = 0

    for source in cfg["sources"]:
        src_root = Path(source["path"])
        if not src_root.exists():
            print(f"warn: source path missing: {src_root}; skipping")
            continue
        src_classes = load_source_classes(src_root)
        class_map = source["class_map"]
        src_name = source["name"]

        for split in ("train", "valid"):
            img_dir = src_root / split / "images"
            lbl_dir = src_root / split / "labels"
            if not img_dir.exists():
                continue
            for img_path in sorted(img_dir.iterdir()):
                stem = img_path.stem
                src_lbl = lbl_dir / f"{stem}.txt"
                if not src_lbl.exists():
                    continue
                file_counter += 1
                new_stem = f"{src_name}_{file_counter:08d}"
                dst_img = out_root / split / "images" / f"{new_stem}{img_path.suffix.lower()}"
                dst_lbl = out_root / split / "labels" / f"{new_stem}.txt"
                wrote = remap_label_file(
                    src_lbl, dst_lbl, src_classes, class_map, target_classes
                )
                if not wrote:
                    if dst_lbl.exists():
                        dst_lbl.unlink()
                    continue
                shutil.copy(img_path, dst_img)
                total_images += 1
                for line in dst_lbl.read_text().splitlines():
                    cid = int(line.split()[0])
                    counts[target_classes[cid]] += 1

    out_yaml = {
        "path": str(out_root.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "names": {i: name for i, name in enumerate(target_classes)},
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(out_yaml, sort_keys=False))

    print(f"\nMerged dataset written to: {out_root}")
    print(f"Total images kept: {total_images}")
    print("Per-class label counts:")
    for c in target_classes:
        print(f"  {c:24s} {counts[c]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("tools/merge_config.yaml"))
    args = parser.parse_args()
    merge(args.config)


if __name__ == "__main__":
    main()
```

Run it:

```powershell
python tools/merge_datasets.py --config tools/merge_config.yaml
```

Read the per-class counts at the bottom of the output. **This is your first real diagnostic moment.** If `bark` has 12 images and `bug` has 9000, you have a class imbalance problem. Note it; we address it after the first training run.

### Step 1.9: Manual label spot-check

This step is non-negotiable and is also the step you will most want to skip. Don't.

Open `data/processed/seegreen_v1/` and:

1. Pick 50 random images per class, view them with their labels overlaid (write a small viewer script, see below).
2. Note any obviously wrong labels in `data/LABEL_NOTES.md`.
3. If any one source dataset is producing >20% wrong labels, drop it from `merge_config.yaml` and re-run the merge.

Spot-check viewer script `tools/view_dataset.py`:

```python
"""Show random images with YOLO bounding boxes overlaid.

Press any key for next image, q to quit.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml


def load_classes(yaml_path: Path) -> list[str]:
    cfg = yaml.safe_load(yaml_path.read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def yolo_box_to_xyxy(box: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    cx, cy, bw, bh = box
    x1 = int((cx - bw / 2) * w)
    y1 = int((cy - bh / 2) * h)
    x2 = int((cx + bw / 2) * w)
    y2 = int((cy + bh / 2) * h)
    return x1, y1, x2, y2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/processed/seegreen_v1"))
    parser.add_argument("--split", default="train", choices=["train", "valid"])
    parser.add_argument("--cls", default=None, help="Optional class name filter")
    args = parser.parse_args()

    classes = load_classes(args.root / "data.yaml")
    images_dir = args.root / args.split / "images"
    labels_dir = args.root / args.split / "labels"

    paths = list(images_dir.iterdir())
    random.shuffle(paths)

    for img_path in paths:
        lbl = labels_dir / f"{img_path.stem}.txt"
        if not lbl.exists():
            continue
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        if args.cls is not None:
            cid = classes.index(args.cls)
            if not any(int(r[0]) == cid for r in rows):
                continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for r in rows:
            cid = int(r[0])
            x1, y1, x2, y2 = yolo_box_to_xyxy([float(x) for x in r[1:5]], w, h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, classes[cid], (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("dataset viewer", img)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

Run for each class:

```powershell
python tools/view_dataset.py --cls bug
python tools/view_dataset.py --cls flower
# ...
```

You are checking for: are the boxes tight? Are the labels right? Are the images representative of what your Pi will see?

### Step 1.10: First training run

Create `configs/train_v1.yaml` (Ultralytics-friendly hyperparameter file):

```yaml
# YOLOv8 training overrides for SeeGreen Stage 1 v1.
model: yolov8n.pt
data: data/processed/seegreen_v1/data.yaml
epochs: 80
imgsz: 640
batch: 16          # reduce to 8 if you OOM on a small GPU
patience: 20       # early stopping
device: 0          # 0 for GPU, 'cpu' for CPU. Drop the line on Colab.
optimizer: auto
lr0: 0.01
cos_lr: true
close_mosaic: 10
project: runs/detect
name: seegreen_v1
seed: 42

# Augmentations (lean for nature; over-augmenting hurts insects)
hsv_h: 0.015
hsv_s: 0.5
hsv_v: 0.4
degrees: 5
translate: 0.05
scale: 0.4
shear: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.0
copy_paste: 0.0
```

Run:

```powershell
yolo detect train cfg=configs/train_v1.yaml
```

Or, if `cfg=` does not pick up your yaml in the version you have, pass overrides directly:

```powershell
yolo detect train model=yolov8n.pt data=data/processed/seegreen_v1/data.yaml epochs=80 imgsz=640 batch=16 device=0 project=runs/detect name=seegreen_v1
```

Training time:

| Hardware | Epoch time at imgsz=640, batch=16 | 80 epochs total |
|---|---|---|
| RTX 4070 / 4080 / 3080+ | 30-60 sec | 45-90 min |
| RTX 3060 / 4060 (8GB) | 1-2 min | 1-3 hours |
| Colab T4 free | 1-3 min | 2-4 hours |
| CPU (20+ core desktop) | 10-20 min | overnight |
| CPU (laptop) | 30+ min | not recommended |

Output goes to `runs/detect/seegreen_v1/`. The best weights land at `runs/detect/seegreen_v1/weights/best.pt`. Copy them:

```powershell
Copy-Item runs/detect/seegreen_v1/weights/best.pt models/seegreen_detector_v1.pt
```

### Step 1.11: Read the metrics

Open `runs/detect/seegreen_v1/results.csv` and look at the last row, plus the auto-generated plots in the same folder.

The metrics that matter, in order:

1. **mAP50** (column `metrics/mAP50(B)`). Single best summary number. >0.55 means the model has learned the task at all. >0.7 is solid for a first pass.
2. **mAP50-95**. Stricter. Can ignore on first pass; meaningful once mAP50 is healthy.
3. **Precision / Recall** per class. Auto-plotted as `confusion_matrix.png`, `P_curve.png`, `R_curve.png`, `PR_curve.png`.

If mAP50 is below 0.4, do **not** train longer. Go to Step 1.12.

### Step 1.12: Error analysis

This is the single most valuable step in the project for your learning. Do not skip it.

Create `notebooks/error_analysis.ipynb` and walk through:

1. **Per-class precision and recall.** Read `confusion_matrix.png`. Look for: which classes are confused with which? Common patterns:
   - `flower` confused with `leaf`: under-discriminative on plants. Likely needs more flower images with clear flower/leaf separation.
   - `bug` confused with `leaf` (or with background): tiny subjects against busy foliage. Likely needs more in-the-wild bug imagery, not the agricultural pest skew of `roboflow-100/insects-mytwu`.
   - `bark` low recall everywhere: too few `bark` examples, or `bark` examples too similar to background.
2. **Worst predictions.** Run inference on the validation set with low confidence threshold and find images where the model is most wrong:

```python
from pathlib import Path
from ultralytics import YOLO
import cv2

model = YOLO("models/seegreen_detector_v1.pt")
val_imgs = Path("data/processed/seegreen_v1/valid/images")

# Run a metrics-aware val to get per-image stats:
metrics = model.val(data="data/processed/seegreen_v1/data.yaml", split="val", save_json=True)
print(metrics.box.maps)  # per-class mAP50-95
```

Then, for visual error analysis, write a small script that overlays predictions and ground truth on the same image and saves the worst N to a `runs/detect/seegreen_v1/worst/` folder. Look at them. Form hypotheses.

3. **Triage table.** Create `data/ERROR_TRIAGE.md`:

```markdown
# Phase 1 Error Triage v1

## Symptom: mushroom recall = 0.21
- Possible cause 1: only 180 mushroom images in training set. (likely)
- Possible cause 2: mushroom images all from one source, low diversity. (possible)
- Possible cause 3: model size too small. (unlikely at this point)

Decision: add 1-2 more mushroom datasets, retrain.

## Symptom: flower precision high, recall low
- ...
```

This file is the single most useful artefact in this phase. It is the record that you understood your model, not just trained it.

### Step 1.13: Iterate

Pick the **single biggest issue** from Step 1.12 and fix it. One change per training run; never two.

Common iteration moves:

- **More data for an underperforming class.** Add another source dataset to `merge_config.yaml`, re-run merge, retrain.
- **Drop a bad source.** If one source is contributing >20% noise, comment it out, re-run merge, retrain.
- **Try yolov8s instead of yolov8n.** Bigger, slower, ~2x parameters. Often a free 5-10% mAP50 bump on small datasets. We will need to weigh this against Pi inference cost in Phase 3.
- **Adjust augmentation.** If small objects (insects) suffer, reduce `scale` and `mosaic`. If large objects (mammals) suffer, increase them.

Repeat training, evaluation, triage. Stop when success criteria are met.

> Heuristic: budget **3 training runs maximum** before Phase 2. The point is not a state-of-the-art detector, the point is one that is good enough to drive the toy. You can always come back and improve it after Phase 5 walks reveal what really matters.

### Step 1.14: Test on a real webcam

Update Phase 0's webcam script to load *your* model. Copy `src/webcam_detect.py` to `src/webcam_seegreen.py` and change the model line:

```python
model = YOLO("models/seegreen_detector_v1.pt")
```

Run:

```powershell
python src/webcam_seegreen.py
```

Hold up nature photos on your phone, or step outside if you can. Sanity check: do the labels make sense? Does the FPS hold up? This is the first time SeeGreen looks like the product fiction in the overall plan.

### Step 1.15: Commit and tag

```powershell
git add tools/ configs/ src/webcam_seegreen.py data/CLASSES.md data/CLASS_INTENT.md data/SOURCES.md data/LABEL_NOTES.md data/ERROR_TRIAGE.md notebooks/error_analysis.ipynb requirements.txt
git commit -m "Phase 1: stage 1 coarse detector v1, mAP50=<your number>"
git tag phase-1-v1
```

Models stay out of git per `.gitignore`. Track them via Roboflow versioning, Hugging Face Hub, or a simple `models/MODELS.md` ledger:

```markdown
# Model ledger

| File | Phase | Source | Date | mAP50 | Notes |
|---|---|---|---|---|---|
| seegreen_detector_v1.pt | 1 | yolov8n FT, runs/detect/seegreen_v1 | 2026-MM-DD | 0.62 | first usable detector |
```

---

## 8. Acceptance Tests

- [ ] `data/CLASSES.md` and `data/CLASS_INTENT.md` exist and have one line of intent per class.
- [ ] `data/SOURCES.md` lists every source dataset with workspace, version, and class mapping.
- [ ] `tools/fetch_datasets.py`, `tools/merge_config.yaml`, `tools/merge_datasets.py`, `tools/view_dataset.py` all run without error.
- [ ] `data/processed/seegreen_v1/` exists with non-empty `train/` and `valid/` subdirectories and a `data.yaml`.
- [ ] Per-class image counts are not catastrophically imbalanced (worst class >= 10% of best class, or you have written down why not in `ERROR_TRIAGE.md`).
- [ ] A training run has completed without errors and produced `models/seegreen_detector_v1.pt`.
- [ ] mAP50 >= 0.55, per-class recall >= 0.40 for at least 7 of the 9 classes.
- [ ] `data/ERROR_TRIAGE.md` documents at least the top 3 weakest classes and a hypothesis for each.
- [ ] `src/webcam_seegreen.py` runs and shows visibly correct boxes on at least 5 informal test images.
- [ ] `models/MODELS.md` ledger is updated.
- [ ] Phase 1 committed and tagged.

---

## 9. Common Pitfalls and Fixes

### "OOM (CUDA out of memory)" during training

Lower `batch`. Halve it until it fits: 16 -> 8 -> 4. Also try `imgsz=512` instead of 640.

### Training looks like it is making no progress

- Check the dataset actually has labels: `Get-ChildItem data\processed\seegreen_v1\train\labels | Measure-Object`. If 0, your merge config is wrong.
- Check `data.yaml` paths are valid by running `yolo detect val model=yolov8n.pt data=data/processed/seegreen_v1/data.yaml`.

### One class has near-zero precision and recall

You almost certainly do not have enough images for that class, or the class definition is too vague. Add data; or merge the class into another (e.g., fold `mushroom` into `flower` if you cannot get enough mushroom data, then split it back out later).

### Validation mAP keeps oscillating

- Lower `lr0` (try 0.005).
- Increase `patience` (60). Some datasets take longer to converge.
- Ensure your val set is not too small (~10% of total or 200+ images, whichever is more).

### Labels look correct in `view_dataset.py` but training still does not converge

- Check that boxes are in YOLO normalised format (cx, cy, w, h all in [0,1]). Roboflow exports do this correctly, custom annotation might not.
- Look at the actual raw label files: `Get-Content data\processed\seegreen_v1\train\labels\<some>.txt`. Should be `class_id cx cy w h`, all space-separated.

### Roboflow rate-limits or 401 errors during fetch

- Free tier has hourly download caps. Wait an hour, or paginate by running the fetch script once per source.
- Re-check `ROBOFLOW_API_KEY` in `.env`. The key must come from Workspace settings (not personal).

### My laptop has no GPU

Use Colab. Upload `data/processed/seegreen_v1/` (zipped) to Drive. In a Colab notebook:

```python
!pip install ultralytics
from google.colab import drive
drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/seegreen/seegreen_v1.zip -d /content/data
!yolo detect train model=yolov8n.pt data=/content/data/seegreen_v1/data.yaml epochs=80 imgsz=640 batch=16 device=0
```

Then copy `runs/detect/train/weights/best.pt` back to your laptop.

### My model is overfitting (training mAP high, val mAP low)

- More data. This is almost always the answer.
- Increase augmentation: `mosaic`, `scale`, `degrees`. But not so much that small classes (insects) get destroyed.
- Add dropout: not directly exposed in Ultralytics CLI. Use `yolov8s` instead of `yolov8n`; the slightly larger model regularises the dataset better in our experience.

### A class is consistently confused with another

This is informative, not a failure. Common: `flower` <-> `fruit_or_seed`, or `bug` <-> `leaf` (small dark subjects against busy foliage). The fix is typically more diverse training data for both classes, or relabelling the worst confusing examples.

---

## 10. Definition of Done

When all acceptance tests pass and `models/seegreen_detector_v1.pt` exists, Phase 1 is done.

You can move to Phase 2 even if mAP50 is, say, 0.58. We will iterate on the detector after Phase 5 once we know what real-walk failures look like. **Do not chase a 0.85 mAP50 in Phase 1.** That is a Phase 5 problem.

---

## 11. What's Next

Phase 2 trains the **Stage 2 fine classifier** that runs on a single cropped detection. Phase 2 reuses none of the Phase 1 code but reuses every lesson you learned about data hygiene. The classifier is an easier ML problem than the detector, so Phase 2 should feel like a downhill weekend after the climb of Phase 1.
