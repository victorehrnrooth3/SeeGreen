# SeeGreen Phase 1 Error Triage

The single most important artefact in Phase 1. Append a new section after every training run; do not overwrite the previous one. The point is the trail of hypotheses, not the final model.

Format per run:

- **Run name**: e.g. `seegreen_v1` (matches `runs/detect/<name>/`).
- **Date**: ISO date.
- **Headline metric**: mAP50 = ?, mAP50-95 = ?.
- **Per-class table**: precision, recall, mAP50 per class (copy from `runs/detect/<name>/results.csv` last row, or from the auto-generated `confusion_matrix.png`).
- **Symptoms**: what looks broken.
- **Hypotheses**: ranked by likelihood. State each as a falsifiable claim.
- **Decision**: the single change for the next run.

The discipline that matters: **one change per run, never two.** If you change two things and the metric improves, you have learnt nothing.

---

## Template (copy this for each new run)

### Run: `seegreen_vN`
- **Date**: YYYY-MM-DD
- **Headline metric**: mAP50 = 0.??, mAP50-95 = 0.??

#### Per-class metrics

| Class | Precision | Recall | mAP50 | Image count (train) |
|---|---|---|---|---|
| insect | | | | |
| spider | | | | |
| bird | | | | |
| mammal | | | | |
| reptile_amphibian | | | | |
| flower | | | | |
| leaf | | | | |
| fruit_or_seed | | | | |
| mushroom | | | | |
| bark | | | | |

#### Symptoms

(e.g. `mushroom recall = 0.21`; `flower-leaf confusion in confusion matrix off-diagonal`; `bark precision high but recall ~0`.)

#### Hypotheses

1. (Most likely) ...
2. (Possible) ...
3. (Unlikely) ...

#### Decision

Single change for the next run, e.g. "Add a second mushroom dataset (`<workspace>/<project>`) with ~500 more images, retrain identical config, expect mushroom recall to move >= +0.15."

---

(Real entries below.)
