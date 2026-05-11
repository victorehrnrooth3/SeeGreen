# SeeGreen Class Intent: Out-of-Scope Notes

This document captures what is NOT labelled, even when it appears in source datasets. When reconciling labels in `tools/merge_config.yaml`, drop any source class that maps to one of the categories below.

## Globally out of scope

These are never labelled in any class:

- **Humans.** Never labelled. If a source dataset includes `person`, drop that class from the map.
- **Domestic dogs.** Not the project focus. Drop `dog`, `puppy`, etc.
- **Domestic cats.** Same. Drop `cat`, `kitten`, etc.
- **Livestock.** Cows, sheep, pigs, horses, chickens — drop. The product is about wild nature, not farm visits.
- **Cars, buildings, roads, signage.** Drop. (Most nature datasets do not include these, but trail-cam datasets sometimes do.)

## Class-specific scope notes

> Class IDs (0-8) match the order in `data/CLASSES.md`. They are: `bug, bird, mammal, reptile_amphibian, flower, leaf, fruit_or_seed, mushroom, bark`. The previous 10-class taxonomy (with `insect` and `spider` as separate classes) is documented in `CHANGELOG.md` and in the History section of `data/CLASSES.md`.

### bug

- IN: bees, butterflies, beetles, ants, ladybugs, moths, wasps, dragonflies, damselflies, flies, mosquitos, grasshoppers, crickets, caterpillars, true bugs, mantises, earwigs.
- IN: all arachnids — jumping spiders, garden spiders, harvestmen (daddy-longlegs).
- OUT: worms, slugs, snails, centipedes, millipedes (no class for these).
- OUT: ticks, mites (too small to detect reliably at the resolutions the detector runs at).
- Note: `bug` is intentionally a broad umbrella. Public datasets do not cleanly distinguish insects from arachnids (e.g. crop-pest datasets label mites as "red spider"), and forcing the split at the coarse layer imports that noise. The species classifier in Phase 2 still distinguishes individual species cleanly.

### bird

- IN: any avian, perched or flying.
- OUT: eggs, nests, feathers on the ground.

### mammal

- IN: rodents (squirrels, mice, voles), deer, foxes, hares, hedgehogs, bats, badgers, etc.
- OUT: humans, dogs, cats, livestock (see global).
- Edge case: if a dataset has `wildlife` as a single label that covers mammals AND birds AND reptiles, drop the source — it is too coarse.

### reptile_amphibian

- IN: snakes, lizards, geckos, frogs, toads, salamanders, newts, tadpoles.
- OUT: turtles in pet tanks (project is wild nature; turtles in wild lakes are IN).

### flower

- IN: a single bloom, or a visually flowery cluster.
- OUT: unopened buds, whole flower beds shot from far away (label individual blooms instead).

### leaf

- IN: a single recognisable leaf with identifiable shape.
- OUT: leaf litter on the ground (too noisy), whole trees from a distance.

### fruit_or_seed

- IN: berries on a bush, acorns, hazelnuts, conkers, pine cones, beech nuts.
- OUT: supermarket/cultivated fruit, harvested fruit in a basket.

### mushroom

- IN: any fungus visible above ground, including bracket fungi on tree trunks.
- OUT: lichen, mould, slime mould.

### bark

- IN: close-up texture shots of bark on a trunk or branch.
- OUT: whole trees seen from far away (the texture is not visible).

## Why this matters

The quality of the detector depends on how *consistently* you draw these lines. If you label one ambiguous case as `bug` in one image and drop it in another, the model learns nothing about that case. **Be ruthless and consistent.**

## See also

- `data/CLASSES.md` — the canonical class list.
- `data/LABEL_NOTES.md` — running notes from the manual spot-check.
- `data/ERROR_TRIAGE.md` — running hypothesis log after each training run.
