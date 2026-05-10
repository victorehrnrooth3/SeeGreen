# SeeGreen Phase 1 Label Spot-Check Notes

Append to this file while running `tools/view_dataset.py`. The goal is to catch systematic label problems early — before they poison training.

## How to use

1. Run `python tools/view_dataset.py --cls <class_name>` for each of the 10 classes.
2. Eyeball ~50 random images per class.
3. For each problem you see, append a row in the relevant section below.
4. If a single source is responsible for >20% wrong labels, comment it out of `tools/merge_config.yaml` and re-run the merge.

What to look for:

- **Loose boxes** (label is correct but bounding box is much bigger than the object).
- **Wrong labels** (the box is on a leaf but it is labelled `flower`).
- **Missed objects** (the image clearly contains 3 insects but only 1 is boxed).
- **Stock-art / synthetic renders** (cartoonish or 3D-rendered images that will not match real-world inference).
- **Distribution mismatch** (e.g. all `mushroom` images are taken in the same studio with the same lighting).

---

## insect

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## spider

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## bird

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## mammal

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## reptile_amphibian

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## flower

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## leaf

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## fruit_or_seed

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## mushroom

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

## bark

| Source dataset | Image stem | Symptom | Severity |
|---|---|---|---|

---

## Cross-cutting observations

(Free-form. E.g. "All sources skew daytime; few low-light examples — model may struggle in dusk walks.")
