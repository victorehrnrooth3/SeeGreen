# Phase 5: Field Test and Iterate

> **Goal:** Take SeeGreen on real walks, capture every failure mode, and feed those failures back into the detector, the classifier, and the UX until the device feels good.

Phase 5 is the only phase that does not have a clear "done" state. It is a feedback loop. Treat the first three iterations as the "v1.x polish" and anything beyond as v2 territory.

---

## 1. Success Criteria

Phase 5 is doing its job when:

- You have completed at least **3 separate field walks** of >=30 minutes each.
- You have a written `data/FIELD_NOTES.md` with at least 30 logged observations across those walks.
- You have completed at least **one retraining iteration** of the detector or classifier informed by field failures, and recorded the before/after numbers.
- The device correctly identifies at least **20 distinct species** across the walks (not just classes; species).
- You have a clear, written opinion in `data/V2_BACKLOG.md` about what (if anything) you would change for a v2.

---

## 2. Prerequisites

- Phase 4 complete: `app.py` runs, taps work, species cards render.
- Pi assembled in something portable enough to actually walk with (a hand-held case, a small tripod, a strap, anything).
- A charged power source for the Pi: a USB-C power bank rated 5V/3A or higher. A 10,000 mAh bank gives roughly 2-3 hours of SeeGreen runtime.

---

## 3. Time Budget

Open-ended. Reasonable cadence:

| Activity | Cadence |
|---|---|
| Walk + log | ~1 walk per week |
| Triage notes from a walk | 30 min per walk |
| Retrain when triage queue is full | Every 3-4 walks |
| Add a new region biome pack | Multi-weekend project, optional |

---

## 4. What You'll Learn

- How to read your own model in the wild rather than on a validation set.
- The specific gap between "training-image biology" (clean, centered, well-lit) and "field biology" (cluttered, motion-blurred, partial occlusion).
- A disciplined iteration cadence: log -> triage -> single-change retrain -> measure.
- A real opinion about whether you actually want this device to exist or whether iNature in airplane mode is genuinely good enough.

---

## 5. Vibe-Codeability: ~10%

Walking and looking is on you. The retraining tooling reuses Phase 1 / Phase 2 / Phase 3 scripts; you mostly add data and re-run. The triage and learning is entirely human.

---

## 6. Phase 5 Workflow Overview

```
[ Walk ]──► live failures captured by app   ──┐
   │                                          │
   ▼                                          ▼
[ FIELD_NOTES.md ] ◄── you write down what    data/field_failures/<ts>/
                       you saw and what                │
                       the device said                 │
                                                       │
                                                       ▼
                                          [ Triage classifier ]
                                          [ Triage detector   ]
                                          [ Triage UX         ]
                                                       │
                                              ┌────────┼─────────┐
                                              ▼        ▼         ▼
                                      Add data → Retrain → Redeploy to Pi
```

Each loop should be one calendar week or less. Keep diffs small; one change per retraining run.

---

## 7. Step-by-Step

### Step 5.1: Add a "report this" button to the app

Update `src/pi/app.py` so that the species card has a small **"Hmm, that's wrong"** flag in the corner. When tapped, save:

- The full original frame (`frame_bgr`).
- The crop that was sent to the classifier.
- The classifier's top-3 with probabilities.
- The detector's top track for that region (coarse class + confidence).
- A timestamp and a short type tag set by tapping one of three options: `wrong species`, `wrong coarse`, `not actually a thing`.

Sketch (add a `Card.report_rect`, a small "?" or flag glyph; add a state branch in the main loop that captures and saves to `data/field_failures/<ISO timestamp>/`):

```python
import datetime
import json as _json

def save_field_failure(frame_bgr, crop_bgr, top3, track_cls, track_conf, tag: str) -> None:
    ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    out = ROOT / "data" / "field_failures" / ts
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "frame.jpg"), frame_bgr)
    cv2.imwrite(str(out / "crop.jpg"), crop_bgr)
    (out / "report.json").write_text(_json.dumps({
        "tag": tag,
        "top3": top3,
        "track_class": track_cls,
        "track_conf": track_conf,
        "timestamp": ts,
    }, indent=2))
```

This single change is the single most useful one in Phase 5. Without it, post-walk triage is pure memory; with it, triage is data.

### Step 5.2: Plan three diverse walks

Variety beats volume. Aim for three different settings:

1. **Garden / urban park.** Easy mode. Lots of common species, good light. Good for confidence-building.
2. **Woodland edge / mixed forest.** Harder. Low light, vertical clutter, more bark and leaf.
3. **Wetland / pond / meadow.** Different species mix; tests amphibians, dragonflies, water-margin flowers.

Pick a time of day with reasonable light (mid-morning is ideal). Avoid heavy rain on a non-ruggedised prototype.

### Step 5.3: Walk protocol

Bring:

- The Pi (in some kind of holder).
- Power bank.
- A notebook or your phone with notes app open. The device app captures failures automatically; you capture *context*.
- Optional: a real field guide or iNaturalist on your phone, as a ground-truth reference when you do not know the species yourself.

During the walk:

- Stop every 3-5 minutes when you see something. Don't try to scan continuously.
- For each stop, point the device, observe what boxes appear, tap one, read the species card.
- Note in your phone: what *you* think it is (or "I don't know"), what the *device* says, and a one-word category for any failure (`miss`, `wrong-coarse`, `wrong-species`, `flicker`, `slow`, `card-too-long`, etc.).
- Use the app's "report this is wrong" button when relevant.

Try to log **at least 10 observations per walk**.

### Step 5.4: Post-walk triage

Within a day of each walk, sit at the laptop and:

1. **Pull failures off the Pi.**
   ```powershell
   scp -r seegreen@seegreen.local:~/projects/seegreen/data/field_failures ./data/
   ```
2. **Open `data/FIELD_NOTES.md`** and add a section for the walk:

   ```markdown
   ## Walk 2026-MM-DD: Botanical garden, sunny morning

   Camera: Pi v3 module standard FoV
   Power bank: ~25% drained over 50 minutes
   Mean fps observed: ~12
   App build: phase-4-v1

   ### Observations
   | time   | scene                                         | I think it is    | device said           | category        |
   |--------|-----------------------------------------------|-------------------|------------------------|-----------------|
   | 09:42  | bumblebee on white clover                     | Bombus terrestris | insect, then "honey bee" | wrong-species |
   | 09:51  | thrush in oak canopy, mid-distance            | song thrush       | no detection           | miss            |
   | 10:03  | red admiral butterfly, sunny                  | Vanessa atalanta  | correct                | ok              |
   | ...    |                                               |                   |                        |                 |

   ### Captured failures
   - data/field_failures/20260509T094211/  (wrong-species, bumblebee)
   - data/field_failures/20260509T100322/  (wrong-coarse, mistook leaf for flower)

   ### UX notes
   - Card text was hard to read in direct sunlight; bump font or add background opacity.
   - Smoothing felt slow when panning quickly; try min_hits=2.

   ### Hypotheses
   - H1: classifier under-represents bumblebee, over-represents honey bee. (test: count training images per insect species)
   - H2: detector misses small high-up birds. (test: add more tele-shot bird photos)
   ```

3. **Categorise the failures.** Open `data/TRIAGE.md` (rolling document) and update tallies:

   ```markdown
   # Triage tallies (rolling)

   | category         | walks 1-3 | total |
   |------------------|-----------|-------|
   | miss             | 4         | 4     |
   | wrong-coarse     | 2         | 2     |
   | wrong-species    | 7         | 7     |
   | flicker          | 1         | 1     |
   | slow             | 0         | 0     |
   | card-too-long    | 1         | 1     |
   ```

   Whichever bucket dominates dictates your next change.

### Step 5.5: Iterate the classifier (most common need)

If `wrong-species` dominates triage, the classifier is the bottleneck.

The lightest iteration is **adding more data for the species the model gets wrong**, then **resuming training from the previous checkpoint**.

1. For each species your model confuses (typically pairs like `Bombus terrestris` vs `Apis mellifera`), check current image counts:
   ```powershell
   Get-ChildItem data/processed/species_v1/train/bombus_terrestris | Measure-Object
   ```
2. If <100 train images for either, re-run `tools/fetch_inat.py` with a higher `--n` for those species (you can edit the script to take a `--filter` argument).
3. Re-run `tools/clean_and_split.py` with a different `--seed` so the val set rotates.
4. **Resume training**, do not restart from scratch:
   ```powershell
   python src/train_classifier.py --head-epochs 0 --full-epochs 8 --lr-full 5e-5 \
       --out models/species_classifier_v1_1.pt
   ```
   (Modify `train_classifier.py` to optionally load a checkpoint as `--resume`. A 4-line change: load the state dict before the head freeze, skip the head-only stage, start straight in the fine-tune stage with a lower lr.)
5. Re-run `tools/calibrate.py` with the new checkpoint.
6. Re-run `tools/eval_classifier.py` and compare the new confusion matrix to the previous one. **If the targeted pair improved without making other pairs worse, ship.** If other pairs degraded, you over-rotated; add a smaller batch of the targeted species.
7. `scp` the new `.calibrated.pt` to the Pi.

Update `models/MODELS.md`:

```markdown
| species_classifier_v1_1.calibrated.pt | 5 | resume from v1, +400 bumblebee imgs | 2026-MM-DD | top1 0.78 (+0.04) | targeted bombus/apis confusion |
```

### Step 5.6: Iterate the detector

If `miss` or `wrong-coarse` dominates, the detector is the bottleneck.

1. Look at your captured failure frames. Are the missed objects:
   - Too small? Lower `imgsz` is hurting; try training with `imgsz=640` and inferring at 416 if you can afford the fps cost.
   - Out of distribution? (e.g. lots of bird-from-below shots that your training data did not include) Find or annotate more images of that exact framing.
   - The wrong coarse class entirely? (e.g. caterpillars confusing the model) Decide whether to relabel them or to split a coarse class.

2. The cheap iteration:
   - Add 1-2 more Roboflow datasets that target the weak class.
   - Update `tools/merge_config.yaml`.
   - Re-run `tools/merge_datasets.py`.
   - **Resume training** from the previous detector checkpoint at a lower learning rate:
     ```powershell
     yolo detect train model=runs/detect/seegreen_v1/weights/last.pt \
         data=data/processed/seegreen_v1/data.yaml \
         epochs=30 imgsz=640 batch=16 lr0=0.003 \
         project=runs/detect name=seegreen_v1_1
     ```
   - Re-export ONNX, copy to Pi, run `bench.py`. **If mAP50 went up and fps stayed within 10% of baseline, ship.**

3. The expensive iteration: relabel boundary cases. Open the worst few hundred predicted-vs-actual mismatches in your dataset viewer, fix wrong labels in Roboflow, regenerate a new version, redownload, re-merge, retrain. Do this only when adding more data clearly is not enough.

### Step 5.7: Iterate the UX

If `flicker`, `slow`, `card-too-long`, or "felt awkward" dominates, the UX is the bottleneck.

Common Phase 5 UX changes:

- **Increase smoothing**: bump `Tracker(min_hits=4)` to reduce flicker.
- **Decrease smoothing**: bump down to 2 if labels feel laggy when panning.
- **Lower top-N**: reduce `max_tracks` to 5 for cleaner displays.
- **Card copy length**: shorten facts to one sentence max. Move secondary alternates behind a subtle "see alternatives" button if they overwhelm.
- **Sun glare on screen**: add a translucent dark backdrop behind labels (`pygame.SRCALPHA` surface with 50% black fill).
- **Boot time**: if the systemd autostart takes too long, profile imports; `import torch` is the slow culprit. You can pre-warm with a tiny inference call at startup so the first tap does not also pay the JIT/library-init cost.

Update `data/UX_NOTES.md` with the change and the rationale.

### Step 5.8: Decide on the Hailo-8L

After three walks plus one retraining cycle, look at your `data/PI_BENCH.md` and your `data/FIELD_NOTES.md` together.

- If fps >= 8 in shaded woodland and you never wrote `slow` in the notes, **do not buy the Hailo**. The Pi is not the bottleneck.
- If fps drops to 3-5 in cluttered scenes and you find yourself waiting for boxes, the Hailo will help. Order it and follow Phase 3 Step 3.14.
- If species classification accuracy is the issue, the Hailo will not help. Spend the money on better species data instead.

### Step 5.9: Add a second biome pack (optional, v2 stretch)

Once v1 is stable and you want to keep going:

1. Pick a new region (e.g. Mediterranean shrubland for holiday use).
2. Make a new `data/species_list_med.yaml`.
3. Re-run Phase 2 fetch + clean_and_split + train, producing `models/species_classifier_med_v1.calibrated.pt`.
4. Add a "biome" toggle to the app: a small dropdown or radio selector in a settings overlay. Loads a different classifier and metadata file at startup.
5. Detector can stay biome-agnostic (the coarse classes are universal). Only the classifier and metadata need to swap.

Document the biome pack convention in `data/BIOMES.md`:

```markdown
# Biome packs

Each biome pack is a tuple of:
- species_list_<biome>.yaml
- species_metadata_<biome>.json
- models/species_classifier_<biome>.calibrated.pt
- (optional) models/seegreen_detector_<biome>.onnx if you fine-tune regionally

Active biome is configured via $SEEGREEN_BIOME env var or a settings overlay.

Available biomes:
- ne_temperate (default)
- mediterranean
- ...
```

### Step 5.10: Write your v2 backlog

Open `data/V2_BACKLOG.md` and brain-dump everything you would change. Categorise:

```markdown
# v2 backlog

## ML
- Switch to YOLOv8s for the detector; +2-3% mAP, -20% fps; only worth if Hailo is in use.
- Train a separate insect-only fine classifier; insects are 50% of confusions.

## Hardware
- Macro lens attachment for bug close-ups. Liquid lens too pricey; consider ~$10 clip-on.
- E-Ink companion screen for daylight readability.

## UX
- Voice-only mode for hands-free use during binoculars time.
- Walk summary screen at end of session ("you saw 14 species today").

## Ops
- Sync field_failures to S3 for backup and triage from any machine.
- Add a `--profile` flag to app.py that records timing per stage to a CSV.

## Wild ideas
- Pollinator-cam stationary mode (set down at a flower for 30 min, get a visit log).
- "Who lives here?" mode that runs a 5-minute survey and outputs a habitat fingerprint.
```

This file becomes your idea backlog when you decide whether to keep going.

### Step 5.11: Tag the milestone

```bash
git add data/FIELD_NOTES.md data/TRIAGE.md data/UX_NOTES.md data/V2_BACKLOG.md data/field_failures/ models/MODELS.md
git commit -m "Phase 5: walks 1-3, classifier v1.1, UX adjustments"
git tag phase-5-v1.1
```

---

## 8. Acceptance Tests

- [ ] At least 3 walks completed and logged in `data/FIELD_NOTES.md`.
- [ ] At least 30 observations across walks, each categorised.
- [ ] `data/TRIAGE.md` tallies updated.
- [ ] At least one retraining iteration shipped (detector or classifier) with before/after numbers in `models/MODELS.md`.
- [ ] At least 20 distinct species correctly identified across the walks.
- [ ] `data/UX_NOTES.md` lists at least 3 UX adjustments made.
- [ ] `data/V2_BACKLOG.md` exists with categorised ideas.
- [ ] Phase 5 committed and tagged.

When all of these are true, you have completed v1 of SeeGreen and are at a natural decision point: ship as-is, build v2, or call the project complete.

---

## 9. Common Pitfalls and Fixes

### Triage queue grows but no retraining happens

You are accumulating debt. Force the cadence: every 3 walks, set a 4-hour block for retraining, even if the queue feels small. The discipline of regular short retraining cycles beats heroic monthly overhauls.

### Field failures all look the same

Good. That means there is one specific gap. Fix it cleanly and move on. Do not get tempted to fix unrelated things "while you're in there".

### Field failures are extremely diverse and you do not know where to start

This means your model is genuinely under-trained. Go back to Phase 1 / 2 with the lessons learned and add a meaningful amount of new data, then retrain. Single-fix iterations are not the right tool when the model is broadly weak.

### Power bank dies mid-walk

Pi 5 under sustained inference + screen + Wi-Fi pulls 7-9 W. A 10,000 mAh / 5V bank gives ~50-80 minutes; a 20,000 mAh gives 2-3 hours. Plan accordingly. Disable Wi-Fi (`sudo nmcli radio wifi off`) for ~10% extra runtime.

### Pi gets too hot in the sun

Direct sun on a black case will throttle the Pi within minutes. Use a light-coloured case, keep the device in shade between observations, or add a small heatsink-only thermal solution. The fan-in-case combo is fine for ambient up to ~30 C.

### Field failures contain photos of children, faces, neighbours

Add a face blur step to `save_field_failure` if you ever intend to share these. Stay paranoid about privacy; field captures inevitably catch passers-by.

### Retraining seems to make some things worse

You changed too many things at once. Roll back, change one thing, retrain, re-evaluate. The "one change per run" rule is not optional in iterative ML; it is the only way to keep cause and effect attributable.

### "I have walked enough but the device still does not feel finished"

That is the right feeling at this stage. v1 is not finished; v1 is *enough*. Either declare success and use it, or write `v2 design` in the backlog and start fresh with a clearer brief.

---

## 10. Definition of Done

This phase has no "done", only milestones. The first natural milestone, and what we recommend you call SeeGreen v1, is:

> Three walks logged, one retraining iteration shipped, 20 distinct species correctly identified, written v2 backlog.

Beyond that, Phase 5 is the open road. Take or leave it as you wish.

---

## 11. What's Next

There is no Phase 6. The closest thing is to pick the most appealing entry from your `V2_BACKLOG.md` and treat it as a small project of its own. Some natural follow-on directions:

- **Pollinator-cam mode**: stationary device watching a flower patch and producing a visit log. Reuses everything from v1, adds a temporal aggregation layer.
- **Macro hardware**: a clip-on macro lens for the camera plus a fine-tuned insect classifier on close-ups.
- **Plant health diagnostic**: segmentation rather than classification, repurposing Stage 1 to detect disease patches on a leaf.
- **Region pack ecosystem**: scripts that turn an iNaturalist place ID into a downloadable biome pack.

Any of these is a few weekends of work, all building on the v1 foundation. Pick by what you want to learn next, not by what would be most useful.
