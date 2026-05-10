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

### insect

- IN: bees, butterflies, beetles, ants, ladybugs, moths, wasps, dragonflies, flies, mosquitos, grasshoppers, crickets, caterpillars, true bugs, mantises.
- OUT: spiders (separate class), worms, slugs, snails, centipedes, millipedes (no class).

### spider

- IN: all arachnids, including jumping spiders, garden spiders, harvestmen.
- OUT: ticks, mites (too small).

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

The quality of the detector depends on how *consistently* you draw these lines. If you label one ambiguous case as `insect` in one image and drop it in another, the model learns nothing about that case. **Be ruthless and consistent.**

## See also

- `data/CLASSES.md` — the canonical class list.
- `data/LABEL_NOTES.md` — running notes from the manual spot-check.
- `data/ERROR_TRIAGE.md` — running hypothesis log after each training run.
