# SeeGreen: Overall Plan

> A handheld, on-device, live-AR nature companion. Working name: **SeeGreen**. UX codename: **CritterScope**.

This document is the master record of decisions made during ideation. It captures *what* we are building, *why*, what was rejected, and *how* the work is sequenced. Use it as the source of truth when phase-specific docs feel out of sync.

---

## 1. Project Vision in One Paragraph

A small, mostly-offline handheld device that you point at the natural world and that, in real time, draws labelled boxes around the living things it sees. Tap a box and it tells you what the thing is and a short fact about it. Built to feel like a curiosity tool or kids' toy rather than a smartphone app, with the side benefit of being a hands-on edge-AI learning project.

---

## 2. Origin Problem

The motivating observation is "nature blindness": walking through woods or parks and realising you can recognise almost nothing around you with confidence. The first instinct was to build a phone app that classifies plants and animals from photos. Research showed this category is already mature: **iNaturalist**, **Seek**, **Merlin Bird ID**, **PictureThis**, and **PlantNet** cover the snap-and-classify use case well. **iNature** in particular already ships a 100% on-device classifier with 100,000+ species.

So a "better classification app" is not a worthwhile target.

---

## 3. The Differentiator (Why This Project Is Not Pointless)

The core insight that justifies the project:

> Existing apps solve **single-image classification**: one photo in, one species out, one dominant subject per frame. **YOLO-class detection models** solve a fundamentally different problem: real-time multi-object detection on a live stream, with bounding boxes and (optionally) pixel-precise segmentation.

Almost every consumer "AI nature app" on the market today is built on classification. Detection on edge hardware unlocks UX shapes that classification cannot serve, regardless of how good the classifier is.

The four shapes detection unlocks:

1. **Live AR viewfinder**: live boxes and labels on a video stream, panning across a meadow.
2. **Passive monitoring**: a static device watching a feeder or flower patch and logging visits over time.
3. **Behavioural / interaction events**: not just "what is this" but "what is happening" (bee on flower, bird at feeder).
4. **Plant health diagnostics**: pixel-level segmentation of disease, pest damage, lesions on leaves.

We chose **#1 (live AR viewfinder, kids' toy aesthetic)** as the headline use case. It is the most fun to demo, fits the "curiosity tool" framing best, and is the hardest to replicate with iNature's architecture.

---

## 4. What Was Considered and Rejected

| Idea | Rejected because |
|---|---|
| Build a "better classifier than iNature" | Already a saturated market; you would compete on data and polish, neither of which scales for a hobby project. |
| Run iNature on a Raspberry Pi | A hardware reskin of someone else's product. Teaches Pi assembly, not edge AI. The $28 iNature lifetime licence on a $100 rugged Android phone is genuinely a better consumer answer. |
| One giant fine-grained model with 1000+ species classes | Fails on cluttered scenes. Look-alike species compete for the same box and confidence collapses. Either flickering low-confidence garbage or nothing above threshold. |
| Cloud-tethered VLM (GPT-4o, Gemini) for the inference path | Defeats the point. Nature happens where signal does not. Latency is also a felt-bad UX. |
| Single-stage fine-grained detector | Same failure mode as one-giant-model. Detectors are at their best with tens of clean classes, not hundreds of fine-grained ones. |
| Pi Zero 2W as the target platform | Too weak. <1 fps on a YOLOv8n. Will feel broken. |

---

## 5. Architecture: Two-Stage Hybrid

This is the central architectural decision. Everything downstream depends on it.

### Stage 1: Coarse detector (always running on a live stream)

- Roughly **9 coarse classes**: `bug, bird, mammal, reptile_amphibian, flower, leaf, fruit_or_seed, mushroom, bark`. (Was 10 before 2026-05-11; `insect` and `spider` were merged into `bug` — see `CHANGELOG.md`.)
- YOLOv8n class model (~5-10 MB). Latest YOLO version is fine; the version is not the differentiator, the *use* is.
- Trained on a mix of public datasets from Roboflow Universe with class labels collapsed to the coarse scheme.
- Runs at 5-30+ fps on a Pi 5 depending on input resolution and whether an accelerator is attached.

### Stage 2: Fine classifier (on-demand, only when a user taps a box)

- MobileNetV3-Small or EfficientNet-B0 backbone with a custom head.
- Trained on **iNaturalist Open Dataset** crops, scoped to a regional "biome pack" of ~50-100 species.
- Runs in 200-500 ms per tap on a Pi 5.

### Optional Stage 3: Local narrative LLM

- Tiny quantised LLM (Gemma 2B / Llama 3.2 1B) via Ollama.
- Generates one or two sentences of "vibe" per species lookup.
- Optional, can be added in Phase 4 polish if hardware budget allows.

### Why this beats a single model

| Single fine-grained model | Two-stage hybrid |
|---|---|
| Discriminates 1000 species at 12-pixel box scale | Discriminates 9 coarse classes at any scale |
| Confidence collapses in clutter | Confidence stays high in clutter |
| Has to run a giant model live | Live model is tiny, big model runs only on demand |
| Single point of failure | Each stage can be improved independently |

This architecture is also what makes "cheap hardware" viable. The detector is small enough to run live; the heavy classification work is one-shot per user interaction.

---

## 6. Use Case Shape: The CritterScope

The product fiction we are designing toward:

> A small handheld device with a 4-5" touchscreen. You point it at a flower patch. Live boxes appear with friendly coarse labels: "bug", "flower", "bug", "leaf". You tap the leftmost bug. The screen shows a species card: "Common red soldier beetle. *Rhagonycha fulva*. Often called the bonking beetle for reasons that become clear if you watch them long enough." A back arrow returns to the live view.

UX principles, derived from this picture:

1. **Live first, snap second.** Default state is a live viewfinder, not a capture-then-classify flow.
2. **Coarse labels are friendly, fine labels are precise.** "bug" with confidence is better than five flickering Latin names.
3. **Calibrated uncertainty is shown.** "I'm not sure" is a feature, not a failure.
4. **Tactile and toy-like.** Big touch targets, readable type, optional speaker for audio. No swipe gestures borrowed from smartphones.
5. **Works offline.** The whole point.

---

## 7. Hardware Decisions

### Tier comparison

| Setup | Approx total cost | Live fps (YOLOv8n @ 320px) | Verdict |
|---|---|---|---|
| Pi Zero 2W | ~$15 | <1 | Rejected. |
| Pi 4 (4GB) CPU only | ~$55 | 3-6 | Workable, sluggish. |
| Pi 4 + Coral USB | ~$115 | 25-40 | Comfortable. |
| Pi 5 (4GB) CPU only | ~$60 | 8-15 | **Default choice.** |
| Pi 5 + Hailo-8L (AI Kit) | ~$130-150 | 30-60 at 640px | Smooth, future-proof. |
| Orange Pi 5 (RK3588 NPU) | ~$70 | 20-30 | Good alternative if you like tinkering. |

### Chosen baseline (D1)

- **Raspberry Pi 5, 4GB**.
- **Pi Camera Module 3** (autofocus, important for nature subjects at varying distance).
- **Waveshare 4.3" or 5" DSI touchscreen** (or any HDMI screen during development).
- **Active cooling case** (Pi 5 throttles thermally without it).
- **Official Pi 5 27W PSU** (Pi 5 is fussy; do not reuse a Pi 4 charger).
- **microSD 32GB+ Class 10 (or A2)**.
- **No accelerator on day one.** Add the Pi AI Kit (Hailo-8L) later if Phase 3 latency feels bad after optimisation.

Estimated total: **$130-180** including screen and case.

---

## 8. Region Decision (D2)

- **Default region: Northern Europe deciduous / mixed forest.** Covers a manageable species count with high overlap with where the project owner walks.
- This is changeable and the system is region-agnostic by design. The "biome pack" is a swap-out artifact (one detector + one classifier + one species metadata file).
- Future biome packs are a unit of expansion: each one is a few weekends of additional data work.

---

## 9. Data Strategy Decision (D3)

- **Existing data first. Custom collection only as gap-filling.**
- Stage 1 (detector) data sources:
  - **Roboflow Universe** for pre-labelled detection datasets (search "insect detection", "bird detection", "flower detection", etc.).
  - **MegaDetector** (Microsoft) as a baseline animal detector to bootstrap or sanity-check.
- Stage 2 (classifier) data source:
  - **iNaturalist Open Dataset** via the AWS Open Data registry, or **GBIF** mediated downloads.
- Custom data is acceptable in two cases only: a coarse class with no usable public dataset, or a regional species the public data underrepresents.

This decision saves an estimated 2-4 weekends.

---

## 10. Phase Map

| Phase | Goal | Realistic effort | Vibe-codeability |
|---|---|---|---|
| 0 | Local dev environment, YOLO running on laptop webcam | 1 evening | ~95% |
| 1 | Trained Stage 1 coarse detector | 2-3 weekends | ~40% |
| 2 | Trained Stage 2 species classifier | 1 weekend | ~75% |
| 3 | End-to-end inference loop running on Pi 5 | 1 weekend (+ debug evening) | ~65% |
| 4 | Toy-grade UX with tap-to-classify and species cards | 1-2 weekends | ~85% |
| 5 | Field test, error logging, iteration | Ongoing | ~10% |

**Total to first working prototype: 5-8 weekends.** Phase 1 dominates and is the part where the project actually trains you.

---

## 11. Where the Real Learning Lives

This is captured in detail in the per-phase docs but worth recording at the top level so the project does not collapse into pure vibe-coding:

1. **Dataset assembly judgment** (Phase 1). Resolving label schema mismatches across source datasets, deciding what counts as `bug` vs out-of-scope (mites, worms, snails), deciding whether to keep visually ambiguous classes. AI can write merge scripts; AI cannot make these schema decisions for you.
2. **Failure-mode diagnosis on real data** (Phase 1). Reading confusion matrices and the worst predictions on your own validation set, and forming a hypothesis for why your model is bad. This is the single most transferable ML skill in the project.
3. **Hardware bring-up** (Phase 3). Camera ribbon orientation, undervoltage warnings, libcamera config, screen rotation, touch coordinate mapping. Predictable but slow.
4. **Pi-side latency engineering** (Phase 3). Threading capture and inference, frame dropping, input resolution choice, model export format.
5. **Threshold and smoothing tuning** (Phase 4). Per-class confidence thresholds, temporal smoothing window, top-N cap. Tuned by hand on real walks.

The cross-cutting rule: **vibe the boilerplate, read every line that touches *your data* or *your hardware*.**

---

## 12. Definition of "First Working Prototype"

We will call the project a success at v1 when all of the following are true:

- Pi 5 boots into a live viewfinder showing labelled boxes for the 9 coarse classes.
- Frame rate is at least 5 fps with smoothed labels (no visible flicker).
- Tapping a box pulls up a species card within 1 second showing common name, Latin name, confidence, and one-sentence fact.
- The full pipeline runs in airplane mode (no internet) for the chosen biome pack.
- The device has been taken on at least three real walks and has correctly identified at least 20 distinct species.

Stretch goals beyond v1:
- Local LLM narrative layer.
- Audio readout via TTS.
- Macro lens attachment for insect close-ups.
- Second biome pack (download-on-demand model swap).

---

## 13. Open Questions / Deferred Decisions

These are deliberately not decided yet. They will be revisited during the relevant phase.

- **Display library choice** for the Pi (pygame vs OpenCV-only vs Kivy vs Qt). Decided in Phase 4.
- **Touch input mechanism** (capacitive touchscreen taps vs physical button + reticle). Decided in Phase 4.
- **Whether to add the Hailo-8L accelerator.** Decided after Phase 3 measurements.
- **Whether to ship a narrative LLM.** Decided in Phase 4 once base UX is stable.
- **Final list of species in the regional pack.** Drafted in Phase 2, refined after Phase 5 walks.

---

## 14. Glossary

- **Detection** vs **Classification**. Detection finds *where* objects are (bounding boxes) and *what* they are. Classification only assigns one label to a whole image. SeeGreen uses both: detection for live view, classification for fine species ID.
- **Stage 1 / Stage 2**. The two halves of our hybrid model. Stage 1 is the always-on coarse detector. Stage 2 is the on-tap fine species classifier.
- **Biome pack**. The set of artefacts (detector weights + classifier weights + species metadata) for a single region.
- **YOLO**. A family of real-time detection architectures. We use a YOLOv8/v11/v26-class small variant (n or s).
- **Hailo-8L / Coral / Edge TPU**. Small AI accelerator chips that plug into a Pi. Optional.
- **mAP / mAP50**. Mean average precision, the standard detection accuracy metric. mAP50 is mAP at 0.5 IoU threshold; the more forgiving variant.
- **iNaturalist Open Dataset**. A free, expert-labelled species image corpus released under permissive terms.
- **Roboflow Universe**. A community archive of labelled computer-vision datasets in YOLO format.

---

## 15. References and Further Reading

- Ultralytics docs: <https://docs.ultralytics.com/>
- iNaturalist Open Dataset: <https://github.com/inaturalist/inaturalist-open-data>
- Roboflow Universe: <https://universe.roboflow.com/>
- Raspberry Pi AI Kit (Hailo-8L): <https://www.raspberrypi.com/products/ai-kit/>
- picamera2 docs: <https://github.com/raspberrypi/picamera2>
- MegaDetector: <https://github.com/microsoft/CameraTraps>
- Ollama (for local LLM): <https://ollama.com/>

---

## 16. Document Map

This master plan is the index. Detailed implementation guides per phase live alongside it:

- `PHASE_0_local_dev_environment.md`
- `PHASE_1_coarse_detector.md`
- `PHASE_2_fine_classifier.md`
- `PHASE_3_pi_deployment.md`
- `PHASE_4_toy_ux.md`
- `PHASE_5_field_test_iterate.md`

Each phase doc is written to be detailed enough to hand to an implementation agent with the instruction "execute". Read this overall plan first; it sets the context the phase docs assume.
