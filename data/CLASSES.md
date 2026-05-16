# SeeGreen Stage 1 Coarse Detector: Classes

This is the canonical class list for the Stage 1 coarse detector. The integer IDs here are the IDs used in the merged YOLO dataset (`data/processed/seegreen_v1/data.yaml`). Do not renumber without re-running `tools/merge_datasets.py`.

| ID | Name              | Intent (one line) |
|----|-------------------|---|
| 0  | bug               | Any clearly visible six- or eight-legged arthropod, including winged. Caterpillars are IN. Spiders and harvestmen are IN. Worms are OUT. Mites/ticks are OUT (too small to detect reliably). |
| 1  | bird              | Any avian, perched or in flight. Eggs and nests are OUT. |
| 2  | mammal            | Any non-avian non-reptile vertebrate, EXCLUDING humans, dogs, and cats (see `CLASS_INTENT.md`). Rodents, deer, foxes, hares all IN. |
| 3  | reptile_amphibian | Snakes, lizards, frogs, toads, salamanders, newts. Tadpoles are IN. |
| 4  | flower            | A bloom or visually flowery cluster. Buds that have not opened are OUT. Whole flower beds shot from far away are OUT (label individual blooms). |
| 5  | leaf              | A single recognisable leaf (front-facing, identifiable shape). NOT a whole tree. Leaf litter on the ground is OUT (too noisy). |
| 6  | fruit_or_seed     | Berries, acorns, nuts, seeds, cones. Cultivated supermarket fruit is OUT (project is about wild nature). |
| 7  | mushroom          | Fungi visible above ground. Includes mushroom caps and clusters. Bracket fungi on trees are IN. Lichen is OUT. |
| 8  | bark              | A close-up texture shot of tree bark on a trunk or branch. Whole trees from far away are OUT. |

## Why exactly 9?

Coarse detection is a much easier learning problem than fine detection. With 9 well-separated classes, a YOLOv8n converges in 50-100 epochs on small data. With 30 classes you need much more data to keep recall up. We will revisit class count after Phase 5 walks reveal what real failures look like.

The previous taxonomy had 10 classes with `insect` and `spider` separated. They were merged into `bug` because (a) public spider detection datasets are very sparse, and (b) the insect/spider boundary is already inconsistent in the source data we *do* have (the pinned `roboflow-100/insects-mytwu` dataset literally contains a class called `red spider` that is actually a crop pest mite). Stage 2 — which is where species-level distinctions actually live — does not consult the coarse class, so the merge is lossless for the product UX.

## Editing this file

If you add or remove a class:

1. Update this table.
2. Update `tools/merge_config.yaml` `target_classes` in the same order.
3. Re-run `tools/merge_datasets.py` to regenerate the merged dataset with new IDs.
4. Retrain — old weights are now incompatible with the new class IDs.
5. Append a dated entry to `CHANGELOG.md` describing what moved and why.

## See also

- `data/CLASS_INTENT.md` — explicit out-of-scope notes (humans, pets, distant trees, etc.).
- `Documentation/PHASE_1_coarse_detector.md` Section 1.1.
- `CHANGELOG.md` — record of taxonomy changes over time.

## History

Past taxonomies are preserved here in collapsed form. The full rationale and the list of files touched in each transition lives in `CHANGELOG.md`.

### v0 (pre-2026-05-11): 10 classes

The original strawman taxonomy from `Documentation/PHASE_1_coarse_detector.md` Step 1.1:

```
0 insect  1 spider  2 bird  3 mammal  4 reptile_amphibian
5 flower  6 leaf    7 fruit_or_seed   8 mushroom   9 bark
```

`insect` and `spider` were merged into `bug` on 2026-05-11 (see `CHANGELOG.md` for the full rationale). All other class slots shifted down by one ID. No trained weights existed at the time of the transition, so the renumbering was free.
