# SeeGreen Stage 1 Coarse Detector: Classes

This is the canonical class list for the Stage 1 coarse detector. The integer IDs here are the IDs used in the merged YOLO dataset (`data/processed/seegreen_v1/data.yaml`). Do not renumber without re-running `tools/merge_datasets.py`.

| ID | Name              | Intent (one line) |
|----|-------------------|---|
| 0  | insect            | Any clearly visible six-legged arthropod, including winged. Caterpillars are IN. Spiders are OUT (separate class). Worms are OUT. |
| 1  | spider            | Any arachnid. Web-spinners and ground hunters both count. Harvestmen (daddy-longlegs) are IN. Mites/ticks are OUT (too small to detect reliably). |
| 2  | bird              | Any avian, perched or in flight. Eggs and nests are OUT. |
| 3  | mammal            | Any non-avian non-reptile vertebrate, EXCLUDING humans, dogs, and cats (see `CLASS_INTENT.md`). Rodents, deer, foxes, hares all IN. |
| 4  | reptile_amphibian | Snakes, lizards, frogs, toads, salamanders, newts. Tadpoles are IN. |
| 5  | flower            | A bloom or visually flowery cluster. Buds that have not opened are OUT. Whole flower beds shot from far away are OUT (label individual blooms). |
| 6  | leaf              | A single recognisable leaf (front-facing, identifiable shape). NOT a whole tree. Leaf litter on the ground is OUT (too noisy). |
| 7  | fruit_or_seed     | Berries, acorns, nuts, seeds, cones. Cultivated supermarket fruit is OUT (project is about wild nature). |
| 8  | mushroom          | Fungi visible above ground. Includes mushroom caps and clusters. Bracket fungi on trees are IN. Lichen is OUT. |
| 9  | bark              | A close-up texture shot of tree bark on a trunk or branch. Whole trees from far away are OUT. |

## Why exactly 10?

Coarse detection is a much easier learning problem than fine detection. With 10 well-separated classes, a YOLOv8n converges in 50-100 epochs on small data. With 30 classes you need much more data to keep recall up. We will revisit class count after Phase 5 walks reveal what real failures look like.

## Editing this file

If you add or remove a class:

1. Update this table.
2. Update `tools/merge_config.yaml` `target_classes` in the same order.
3. Re-run `tools/merge_datasets.py` to regenerate the merged dataset with new IDs.
4. Retrain — old weights are now incompatible with the new class IDs.

## See also

- `data/CLASS_INTENT.md` — explicit out-of-scope notes (humans, pets, distant trees, etc.).
- `Documentation/PHASE_1_coarse_detector.md` Section 1.1.
