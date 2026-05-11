# SeeGreen Changelog

A rolling log of decisions that change the project's taxonomy, architecture, or canonical contracts. Append new entries to the top; never overwrite. Trivial code edits go in git history, not here.

---

## 2026-05-11 — Coarse taxonomy simplified, 10 → 9 classes

### What changed

Merged `insect` (was ID 0) and `spider` (was ID 1) into a single coarse class **`bug`** (now ID 0). All other classes keep their previous relative ordering, so IDs shift down by one from `bird` onward.

**Prior taxonomy (10 classes, IDs 0-9):**

```
0 insect  1 spider  2 bird  3 mammal  4 reptile_amphibian
5 flower  6 leaf    7 fruit_or_seed   8 mushroom   9 bark
```

**New taxonomy (9 classes, IDs 0-8):**

```
0 bug     1 bird   2 mammal  3 reptile_amphibian
4 flower  5 leaf   6 fruit_or_seed   7 mushroom   8 bark
```

### Why

1. **No good source data for `spider`.** [data/FIRST_PASS_SOURCES.md](data/FIRST_PASS_SOURCES.md) found zero anchor candidates for `spider` and only three unverified fallback suggestions. Phase 1's acceptance bar requires recall >= 0.40 on >= 8 of 10 classes; `spider` was the most likely class to miss that bar on v1.
2. **The insect/spider boundary is already noisy in the source data.** The pinned `roboflow-100/insects-mytwu` dataset contains a class literally called `red spider` that is actually a crop pest mite (an arachnid), and the existing recommendation in `FIRST_PASS_SOURCES.md` was already to map it to `insect`. Public datasets do not respect the insect/spider boundary cleanly; forcing the split into our coarse layer imports that noise into training.
3. **Stage 2 does not depend on the split.** The species classifier is invoked on the cropped detection and does not consult the coarse class. The 25 species in the prior `insect` + `spider` pools all still route to the same Stage 2 classifier; only the `coarse:` field in `species_list.yaml` collapses.

### Why `bark` is kept (and not replaced with `tree`)

A merge of `bark` into a broader `tree` class was considered and rejected:

- A `tree` class would produce frame-filling, very-high-confidence boxes in any wooded scene, pushing smaller subjects (birds, bugs) off the `max_tracks: 8` visible list in the Phase 4 UX even though YOLO would still detect them.
- The Phase 2 species classifier is trained on **leaf** crops, not whole trees. Tapping a `tree` box would feed a whole-trunk-plus-canopy image into a leaf classifier — a distribution mismatch that produces confidently wrong species suggestions. `bark` close-ups degrade more gracefully (Phase 2 will just be unconfident).
- "Tree" labels in public datasets are wildly inconsistent (single trunk vs forest canopy vs branch-with-leaves) and would contaminate the `leaf` and `bark` boundaries.

`bark` may underperform on v1 because of data scarcity; that is acceptable and called out explicitly. If `data/SECOND_PASS_SOURCES.md` still turns up nothing usable, we drop `bark` cleanly in v1.1 rather than expand it.

### Files updated in this change

Canonical class definitions:
- `data/CLASSES.md`
- `data/CLASS_INTENT.md`
- `tools/merge_config.yaml`

Per-class scaffolding:
- `data/LABEL_NOTES.md`
- `data/ERROR_TRIAGE.md`

Documentation:
- `Documentation/00_OVERALL_PLAN.md`
- `Documentation/PHASE_1_coarse_detector.md`
- `Documentation/PHASE_1_HANDOFF.md`
- `Documentation/PHASE_2_fine_classifier.md`
- `Documentation/PHASE_3_pi_deployment.md`
- `Documentation/PHASE_4_toy_ux.md`

Tooling:
- `tools/_smoke_phase1.py`
- `tools/view_dataset.py`
- `tools/universe_search.py`

Notebooks:
- `notebooks/error_analysis.ipynb`

New files:
- `CHANGELOG.md` (this file)
- `data/SECOND_PASS_SOURCES.md`

### Files preserved unchanged as historical snapshots

- `data/FIRST_PASS_SOURCES.md` — already self-describes as a "v1 snapshot, not the canonical truth". A short banner was added at the top pointing readers at `SECOND_PASS_SOURCES.md`, but the body is intact so the prior research trail is preserved.

### Migration

- Anyone with a partially-built `data/processed/seegreen_v1/` should delete it and regenerate via `python tools/merge_datasets.py --config tools/merge_config.yaml`. Old label files reference the prior class IDs and are no longer valid against the new `data.yaml`.
- Any forked Roboflow datasets stay valid — only the `class_map:` per source in `tools/merge_config.yaml` needs to point old `insect`/`spider` raw labels at `bug` now.
- No trained weights exist yet, so there is nothing to retrain.
