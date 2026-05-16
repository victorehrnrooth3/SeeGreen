# SeeGreen Phase 1: Second-Pass Source Dataset Candidates

> **This is the current shortlist.** It supersedes `data/FIRST_PASS_SOURCES.md`, which is preserved as a historical snapshot from before the 2026-05-11 taxonomy change.
> Snapshot date: **2026-05-11**.
> If a row 404s, looks unfit, or has an unclear license, regenerate fresh candidates with:
> ```powershell
> python tools/universe_search.py --query "bug detection images>500" --top 10
> ```
> See `tools/universe_search.py --help` for filters (image count, stars, model type).

This file lists candidate Roboflow Universe datasets per coarse class, **re-evaluated against the current 9-class taxonomy** (`bug, bird, mammal, reptile_amphibian, flower, leaf, fruit_or_seed, mushroom, bark` — see `data/CLASSES.md`).

**Every row is `UNVERIFIED` until you have personally opened the Universe page, eyeballed sample images, confirmed the license, and clicked "Fork Dataset".** The image-count, version, license, and class-list fields below are best-effort extracts from prior research and remain imprecise.

After you fork:

1. Confirm or correct each field by checking the Universe page itself.
2. Mark the row `FORKED ✓` and append the fork date.
3. Add the source to `tools/fetch_datasets.py` (uncomment its entry in `SOURCES`).
4. Add its raw classes to `tools/merge_config.yaml` `class_map`.

---

## Anchor candidates (one row per coarse class where research found something usable)

| Coarse class | Universe URL | workspace / project-slug | Version | Approx images | License (claimed) | Raw classes (claimed) | Quality note | Status |
|---|---|---|---|---|---|---|---|---|
| bug | https://universe.roboflow.com/roboflow-100/insects-mytwu | `roboflow-100` / `insects-mytwu` | ? | ~995 | CC BY 4.0 | army worm, legume blister beetle, red spider, rice gall midge, rice leaf roller, rice leafhopper, rice water weevil, wheat phloeothrips, white backed plant hopper, yellow rice borer | Benchmark RF dataset; **agricultural pest** focus, weak match for generic "wild bug". `red spider` is technically a mite (arachnid) — under the new merged taxonomy this is no longer a mapping ambiguity; map straight to `bug`. | UNVERIFIED |
| bird | https://universe.roboflow.com/sparrowdhanashree/cub-200-birds | `sparrowdhanashree` / `cub-200-birds` | ? | ~400 | CC BY 4.0 (?) | ~19 bird species (American Pipit, American Redstart, warblers, hummingbirds, woodpeckers, ...) | CUB-200 lineage; natural bird photos. North American skew. Collapse all species to `bird`. | UNVERIFIED |
| mammal | https://universe.roboflow.com/my-game-pics/my-game-pics | `my-game-pics` / `my-game-pics` | ? | ~5138 | CC BY 4.0 | Coyote, Deer, Hog, Rabbit, Raccoon | US East Texas trail-cam style; not European fauna but excludes humans/dogs/cats already. | UNVERIFIED |
| flower | (search recommended — see below) | — | — | — | — | — | Multiple candidates surfaced (e.g. `ahoo/flower-detection-using-yolov5-k82cq`, `data-to-label-flower/flower-fermg`); none promoted to anchor without page check. | TODO: search |
| leaf | https://universe.roboflow.com/makesense/oak-leaf | `makesense` / `oak-leaf` | ? | ~109 | CC BY 4.0 | (oak-leaf focused) | Very small, narrow (single tree species). May be enough seed data; expect to add 1-2 more leaf datasets. | UNVERIFIED |
| fruit_or_seed | https://universe.roboflow.com/snapml-4ubnx/oh-my-berries-2 | `snapml-4ubnx` / `oh-my-berries-2` | ? | ~880 | CC BY 4.0 | Blackberry, Blueberry, Others, Raspberry, Strawberry | Berry-focused. No acorns/cones — `fruit_or_seed` will be partial. Consider adding an acorn/cone dataset. | UNVERIFIED |
| mushroom | https://universe.roboflow.com/tomeritaiworksapce/mushrooms_detection-thy99 | `tomeritaiworksapce` / `mushrooms_detection-thy99` | ? | ~8700 | ? (verify) | ~46 species (e.g. *Agaricus sylvicola*, *Boletus aereus*, *Hydnum repandum*, *Morchella conica*, ...) | Large; species-heavy — collapse all to `mushroom`. License unconfirmed; check before using. | UNVERIFIED |

## Classes with no strong candidate from automated research

These need manual Universe search. Suggested queries are listed; rerun via `tools/universe_search.py` once you have the API key set.

| Coarse class | Suggested searches | Candidates seen but not promoted |
|---|---|---|
| bug (additional spider/arachnid sources to enrich the `bug` class) | `spider detection`, `arachnid yolo`, `bug detection`, `insect detection wild` | `arach-net` (~1.5k); `pascalvoc-ncpwm/spider-skinr` (~348); `spider-identification/spider-dataset` (~1.2k). Under the merged `bug` taxonomy, these are no longer "anchor candidates for a different class" but optional contributors to broaden `bug`. License/classes unverified. |
| reptile_amphibian | `snake detection`, `frog detection`, `lizard detection` | `snake-detection-v5w9p` (~2300, Sri Lanka); `frog-detection-pev8o` (~500). Geography skews tropical. |
| flower | `flower detection yolo`, `wild flower detection` | `ahoo/flower-detection-using-yolov5-k82cq` (~360, 2 classes); `data-to-label-flower/flower-fermg` v10. |
| bark | `tree bark texture`, `tree trunk detection` | `erins-workspace/classifying-tree-genera-based-on-bark-texture-v1` (~200, **classification not detection** — task mismatch); `jacob-carlsson-ruecl/tree-trunks` (~5710, Public Domain, but `trunks` not `bark texture`). **Bark remains the hardest class to source.** If after a second active search no usable detection dataset surfaces, drop `bark` in v1.1 rather than expanding into a `tree` class (see `CHANGELOG.md` for why `tree` was rejected). |

## Re-evaluation of FIRST_PASS rows

For traceability — each row in `data/FIRST_PASS_SOURCES.md` mapped to its current status:

| FIRST_PASS row | v0 class | v1 (current) class | Status |
|---|---|---|---|
| `roboflow-100/insects-mytwu` | insect | bug | **Still valid** — promoted to `bug` anchor. The prior `red spider` mapping note is no longer an ambiguity. |
| `sparrowdhanashree/cub-200-birds` | bird | bird | **Still valid** — unchanged. |
| `my-game-pics/my-game-pics` | mammal | mammal | **Still valid** — unchanged. |
| `makesense/oak-leaf` | leaf | leaf | **Still valid** — unchanged. |
| `snapml-4ubnx/oh-my-berries-2` | fruit_or_seed | fruit_or_seed | **Still valid** — unchanged. |
| `tomeritaiworksapce/mushrooms_detection-thy99` | mushroom | mushroom | **Still valid** — unchanged. |
| FIRST_PASS spider candidates (`arach-net`, `pascalvoc-ncpwm/spider-skinr`, `spider-identification/spider-dataset`) | spider | bug (optional enrichment) | **Demoted** from "anchor candidates for missing class" to "optional contributors to enrich `bug`". Pick one only if `insects-mytwu` proves too narrow (agricultural-pest skew) and you want more arachnid breadth. |
| FIRST_PASS reptile_amphibian candidates | reptile_amphibian | reptile_amphibian | **Still valid** — unchanged. |
| FIRST_PASS flower candidates | flower | flower | **Still valid** — unchanged. |
| FIRST_PASS bark candidates | bark | bark | **Still valid but warn** — both candidates are problematic for the same reasons (one is classification, one is `trunks`-not-`bark`). Treat `bark` as the most likely class to fail v1's recall bar. |

## Mapping hazards seen in research

- `animal-detection-using-yolov8` (insect search false positive) has 12 classes including Dog, Cat, Bird, ..., Snake. Mixed taxonomy — drop or carefully filter.
- `roboflow-100/insects-mytwu` includes a class called `red spider` which is a crop pest mite. Under v0 this was a mapping ambiguity; under the merged v1 taxonomy it maps cleanly to `bug` with no special note required.
- Dataset *type* matters: many bark candidates are **classification** datasets (whole-image label) not **detection** (bounding boxes). Stage 1 is a detector; classification-only datasets cannot be merged.

## How this file was generated

Web research from 2026-05-10 re-evaluated against the 2026-05-11 9-class taxonomy. License and image-count fields are extracted from search snippets and are not authoritative. Class lists are partial. **Treat this as a starting point, not a contract.**

If you want a fresher and more thorough pass, set your `ROBOFLOW_API_KEY` in `.env` and run:

```powershell
python tools/universe_search.py --query "bug detection" --min-images 500 --top 15
python tools/universe_search.py --query "spider detection" --min-images 200 --top 15
```

That hits Roboflow's official `GET /universe/search` endpoint and returns live results. Note that Roboflow's *catalogue* still tags datasets with `insect` and `spider` separately — when populating the new `bug` class you should issue both queries and union the candidate sets in your head.
