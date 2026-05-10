# Phase 1 Handoff: Your Step-by-Step

> Companion to [PHASE_1_coarse_detector.md](PHASE_1_coarse_detector.md).
> The phase doc is the *contract*. This file is the *what's left for you* after the autonomous setup pass.

The autonomous pass has put in place: directory tree, all docs (`data/CLASSES.md`, `CLASS_INTENT.md`, `LABEL_NOTES.md`, `ERROR_TRIAGE.md`, `FIRST_PASS_SOURCES.md`, `models/MODELS.md`), all tooling (`tools/fetch_datasets.py`, `merge_config.yaml`, `merge_datasets.py`, `view_dataset.py`, `universe_search.py`, `error_analysis.py`), training config (`configs/train_v1.yaml`), both notebooks (`notebooks/train_colab.ipynb`, `error_analysis.ipynb`), the webcam test (`src/webcam_seegreen.py`), `.env.example`, and an updated `requirements.txt`. The end-to-end pipeline (synthetic-data → merge → `model.val`) was smoke-tested and passes.

What remains is the genuinely human-only loop: account creation, dataset eyeballing, label spot-check, training execution, and metric interpretation. This file lists each remaining step with **what** to do and the **keywords/skills/concepts** to look up. It is deliberately not a how-to.

---

## Step 1 — Roboflow account + API key

- Create a free account at https://app.roboflow.com/ and a workspace ("seegreen-personal" is fine).
- Workspace Settings -> Roboflow API -> copy the key.
- `Copy-Item .env.example .env` then put the key in `.env`.

**Keywords to look up:** `dotenv` / `python-dotenv`, environment-variable management on Windows, `.env` vs OS-level env vars.

---

## Step 2 — Move project to RTX 3070 laptop, fix OneDrive sync, install CUDA PyTorch

This step belongs **before** dataset download because the data is going to be 10-30 GB. See [TRAINING_PATH.md](../TRAINING_PATH.md) for the full sequence; the short version:

- Get the project onto the 3070 machine (copy or git clone).
- **Resolve OneDrive sync first.** Either symlink `data/raw/` and `data/processed/` to `C:\seegreen_data\`, or move the whole project off OneDrive. If you skip this step you'll have a bad time when 30 GB starts uploading.
- Reinstall PyTorch with the CUDA wheel: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`.
- Verify: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

**Keywords to look up:** NVIDIA driver versioning, `nvidia-smi`, PyTorch CUDA wheels (`cu121` vs `cu118`), NTFS junctions / `mklink /J`, OneDrive Files-On-Demand vs selective sync.

---

## Step 3 — Fork 4-6 candidate datasets on Roboflow Universe

- Open `data/FIRST_PASS_SOURCES.md` and read the candidate table.
- For each row that looks plausible, open the Universe URL, click *Fork Dataset* into your workspace, then *Versions* -> generate a version (default augmentations are fine; we add ours during training).
- If the candidate list is stale or thin (likely for `spider`, `bark`, `reptile_amphibian`), regenerate live candidates with:
  ```powershell
  python tools/universe_search.py --query "mushroom detection images>500" --top 15
  ```
- For each forked dataset, eyeball ~20 sample images on the Universe page **before** committing to it. You're checking: real photos vs stock/synthetic, label consistency, class spread, license.

**Keywords to look up:** Roboflow workspace concepts (workspace / project / version / fork), dataset license types (CC-BY 4.0 vs CC0 vs MIT vs non-commercial), distribution shift between training data and deployment data, "garbage in, garbage out" in supervised learning.

---

## Step 4 — Reconcile each forked dataset's class names into `tools/merge_config.yaml`

- For each forked dataset, uncomment the matching block in `tools/merge_config.yaml` (or copy a template block) and edit:
  - `roboflow.workspace`: your workspace slug.
  - `roboflow.project`: usually preserved from the fork; check the URL of your forked project.
  - `roboflow.version`: the version number in *your* fork (forks usually start at v1).
  - `class_map`: map every raw class name in that dataset to one of the 10 target classes — or omit it (omitted = dropped). Read the dataset's `data.yaml` after fetch if you're unsure of the raw class names.
- Refer back to `data/CLASS_INTENT.md` for the in-scope/out-of-scope rules.

**Keywords to look up:** YAML syntax (anchors, sequences, mappings), label taxonomy collapse, ontology mismatch, "mapping ambiguity" (one raw class that legitimately fits two targets — when in doubt, drop it).

---

## Step 5 — Fetch and merge

```powershell
python tools/fetch_datasets.py
python tools/merge_datasets.py --config tools/merge_config.yaml
```

The merge script will print per-class box counts and warn you about classes with zero labels or severe imbalance (any class < 10% of the largest class). **Read these warnings.** They are your first diagnostic.

**Keywords to look up:** class imbalance, long-tail distribution, "stratified" sampling, weighted loss in object detection.

---

## Step 6 — Manual label spot-check

```powershell
python tools/view_dataset.py --cls insect --limit 50
python tools/view_dataset.py --cls flower --limit 50
# ...one run per class
```

For each class, eyeball ~50 random images. What you're looking for:

- Boxes that are tight and complete (not cropping the object, not enclosing tonnes of background).
- Labels that match what you see.
- Images that look like what your Pi camera will actually see (real photos, varied lighting, varied backgrounds).

Record problems in `data/LABEL_NOTES.md`. If a single source is producing >20% wrong labels, comment it out of `merge_config.yaml` and re-run the merge.

**This step is non-negotiable and is the step you'll most want to skip. Don't.** Skipping it is what makes amateur ML go wrong.

**Keywords to look up:** data-centric AI, "garbage in / garbage out", annotation noise, label-quality audits, the [Karpathy "rules of supervised learning"](https://karpathy.github.io/2019/04/25/recipe/) (informal but excellent).

---

## Step 7 — First training run

On the 3070 laptop (or in Colab via `notebooks/train_colab.ipynb` as a fallback):

```powershell
yolo detect train cfg=configs/train_v1.yaml
```

Output goes to `runs/detect/seegreen_v1/`. Once finished:

```powershell
Copy-Item runs/detect/seegreen_v1/weights/best.pt models/seegreen_detector_v1.pt
```

Update `models/MODELS.md` with the new row.

**Keywords to look up:** Ultralytics CLI, `imgsz` / `batch` / `epochs` trade-off, early stopping (`patience`), cosine LR schedule (`cos_lr`), mosaic augmentation (`mosaic`), why we disable mosaic in the last epochs (`close_mosaic`), `optimizer=auto`. If training OOMs: VRAM management, gradient checkpointing (not needed for `yolov8n` but good to know).

---

## Step 8 — Read the metrics

Open `runs/detect/seegreen_v1/results.csv` and the auto-plotted PNGs. Headline numbers:

- `metrics/mAP50(B)` — your single best summary metric. Need >= 0.55 for Phase 1 to pass.
- `metrics/mAP50-95(B)` — stricter; can be ignored on the first pass.

**Keywords to look up:** Intersection over Union (IoU), precision vs recall, mean Average Precision (mAP), the [PR curve and how AP is computed](https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173), the "0.5" in mAP50 (it's the IoU threshold), confusion-matrix anatomy for object detection (it has both background-as-class and class-as-background errors).

---

## Step 9 — Run the prebuilt error-analysis notebook

Open `notebooks/error_analysis.ipynb` in Jupyter and **Run All**. It prints headline metrics, per-class table sorted worst recall first, training curves, the confusion matrix, and a grid of the **24 worst predictions** with GT in green and predictions in red.

Look at the worst predictions and the off-diagonal confusion matrix cells. Form 2-3 hypotheses about why your model is bad. Write them into `data/ERROR_TRIAGE.md` using the template at the top of that file.

**Keywords to look up:** error analysis (Andrew Ng's deeplearning.ai class has the canonical treatment), data-centric vs model-centric debugging, hard negative mining, "the worst-K" inspection technique, the bias-variance trade-off (mostly for context — at this scale you are virtually never variance-bound).

---

## Step 10 — Iterate

**Discipline rule: one change per training run. Never two.** If you change two things and the metric improves, you cannot tell which one helped.

Common single-knob changes (in roughly the order to try them):

- Add a second source dataset for an underperforming class.
- Drop a noisy source dataset (one where >20% of labels are wrong).
- Bump model from `yolov8n` to `yolov8s` (~2x params, slower at inference, often a free 5-10% mAP50 bump).
- Reduce `scale` and `mosaic` augmentations if small classes (insects) suffer.
- Lower `lr0` (try 0.005) if validation mAP is oscillating.

Budget: **3 runs maximum** before declaring Phase 1 done. The point is a usable detector, not a state-of-the-art one. You'll come back and improve it after Phase 5 walks tell you what really matters.

**Keywords to look up:** ablation studies and ablation discipline, learning-rate scheduling, regularisation via augmentation, model capacity vs data size (the regime where bigger models help), stratified k-fold (overkill here but worth knowing), early stopping vs convergence.

---

## Step 11 — Real-walk webcam test

```powershell
python src/webcam_seegreen.py
```

Hold up nature photos on your phone, or step outside if the laptop will travel. This is sanity, not metrics: do the labels make sense most of the time?

**Keywords to look up:** the inference-vs-training discrepancy (your training data is curated, your webcam sees noisy real frames), domain shift, frame-rate vs accuracy trade-off (we'll exploit this in Phase 3 with smoothing).

---

## Step 12 — Commit and tag

```powershell
git add tools/ configs/ src/webcam_seegreen.py data/CLASSES.md data/CLASS_INTENT.md `
        data/FIRST_PASS_SOURCES.md data/LABEL_NOTES.md data/ERROR_TRIAGE.md `
        notebooks/ requirements.txt models/MODELS.md TRAINING_PATH.md `
        Documentation/PHASE_1_HANDOFF.md
git commit -m "Phase 1: stage 1 coarse detector v1, mAP50=<your number>"
git tag phase-1-v1
```

Models are gitignored; record their existence in `models/MODELS.md`.

---

## Acceptance tests (from the phase doc)

Phase 1 is done when:

- [ ] `data/CLASSES.md` and `data/CLASS_INTENT.md` exist (already true).
- [ ] `data/FIRST_PASS_SOURCES.md` (and rows you actually forked) reflect the dataset assembly.
- [ ] `tools/fetch_datasets.py`, `tools/merge_config.yaml`, `tools/merge_datasets.py`, `tools/view_dataset.py` all run without error.
- [ ] `data/processed/seegreen_v1/` exists with non-empty `train/` and `valid/` and a `data.yaml`.
- [ ] Per-class image counts not catastrophically imbalanced (worst class >= 10% of best, or written down why not).
- [ ] A training run produces `models/seegreen_detector_v1.pt`.
- [ ] mAP50 >= 0.55, per-class recall >= 0.40 for >= 8 of 10 classes.
- [ ] `data/ERROR_TRIAGE.md` documents the top 3 weakest classes with hypotheses.
- [ ] `src/webcam_seegreen.py` runs and visibly works on at least 5 informal test images.
- [ ] `models/MODELS.md` updated.
- [ ] Phase 1 committed and tagged.

---

## What I did NOT do for you (and why)

- **Forking datasets in Roboflow** — gated behind their UI; can only happen in your workspace.
- **Eyeballing dataset quality and spot-checking labels** — the muscle Phase 1 is *meant* to train you in.
- **Taxonomic judgment calls** ("is this caterpillar `insect` or excluded?") — yours.
- **Running training** — no GPU on this machine.
- **Reading the confusion matrix and forming hypotheses** — the single most transferable ML skill in the project per the overall plan; automating it would be doing you a disservice.

## Bonus: the smoke test script

`tools/_smoke_phase1.py` is a one-shot regression test that:

1. Generates synthetic YOLO datasets in two fake "sources".
2. Runs `tools/merge_datasets.py` against them.
3. Calls `model.val(...)` to confirm the merged `data.yaml` is valid.
4. Cleans up after itself.

It was used to verify the autonomous pass works end-to-end before handing off to you. You can re-run it any time with `python tools/_smoke_phase1.py` if you suspect the merge logic is broken, or delete it — it's not part of the Phase 1 deliverable.
