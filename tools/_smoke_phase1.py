"""Internal: end-to-end smoke test for the Phase 1 tooling chain.

Generates a tiny synthetic YOLO dataset, runs merge_datasets.py against it
via a temporary merge_config, and validates that:

  - merge produces a populated data/processed/_smoke/ tree
  - the resulting data.yaml is loadable by Ultralytics
  - `yolo detect val` runs against it without error using the bundled yolov8n.pt

Then cleans up everything it created. This file is internal tooling; you can
delete it after Phase 1 is set up.
"""

from __future__ import annotations

import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = ROOT / "data" / "raw" / "_smoke"
PROCESSED_ROOT = ROOT / "data" / "processed" / "_smoke"
SMOKE_CONFIG = ROOT / "tools" / "_smoke_merge_config.yaml"

CLASSES_TARGET = [
    "insect",
    "spider",
    "bird",
    "mammal",
    "reptile_amphibian",
    "flower",
    "leaf",
    "fruit_or_seed",
    "mushroom",
    "bark",
]


def make_image(path: Path, w: int = 320, h: int = 320, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def make_label(
    path: Path, class_id: int, rng: random.Random
) -> None:
    cx = rng.uniform(0.25, 0.75)
    cy = rng.uniform(0.25, 0.75)
    bw = rng.uniform(0.15, 0.45)
    bh = rng.uniform(0.15, 0.45)
    path.write_text(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def make_source(
    src_root: Path, source_classes: list[str], n_train: int = 8, n_valid: int = 4
) -> None:
    """Create a YOLO-format synthetic source dataset."""
    src_root.mkdir(parents=True, exist_ok=True)
    yaml_path = src_root / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(src_root.resolve()).replace("\\", "/"),
                "train": "train/images",
                "val": "valid/images",
                "names": {i: name for i, name in enumerate(source_classes)},
            },
            sort_keys=False,
        )
    )
    rng = random.Random(hash(str(src_root)) & 0xFFFFFFFF)
    for split, n in (("train", n_train), ("valid", n_valid)):
        (src_root / split / "images").mkdir(parents=True, exist_ok=True)
        (src_root / split / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            cls_id = i % len(source_classes)
            stem = f"{split}_{i:03d}"
            img = src_root / split / "images" / f"{stem}.jpg"
            lbl = src_root / split / "labels" / f"{stem}.txt"
            make_image(img, seed=hash((str(src_root), stem)) & 0xFFFF)
            make_label(lbl, cls_id, rng)


def main() -> int:
    print("[smoke] preparing synthetic sources at", RAW_ROOT)
    if RAW_ROOT.exists():
        shutil.rmtree(RAW_ROOT)
    if PROCESSED_ROOT.exists():
        shutil.rmtree(PROCESSED_ROOT)

    src_a_root = RAW_ROOT / "src_insect_bird"
    src_b_root = RAW_ROOT / "src_flower_leaf_mushroom"
    make_source(src_a_root, ["bee", "butterfly", "sparrow", "robin"])
    make_source(src_b_root, ["rose", "oak_leaf", "fungus"])

    SMOKE_CONFIG.write_text(
        yaml.safe_dump(
            {
                "output_root": str(PROCESSED_ROOT.relative_to(ROOT)).replace("\\", "/"),
                "target_classes": CLASSES_TARGET,
                "sources": [
                    {
                        "name": "src_insect_bird",
                        "path": str(src_a_root.relative_to(ROOT)).replace("\\", "/"),
                        "class_map": {
                            "bee": "insect",
                            "butterfly": "insect",
                            "sparrow": "bird",
                            "robin": "bird",
                        },
                    },
                    {
                        "name": "src_flower_leaf_mushroom",
                        "path": str(src_b_root.relative_to(ROOT)).replace("\\", "/"),
                        "class_map": {
                            "rose": "flower",
                            "oak_leaf": "leaf",
                            "fungus": "mushroom",
                        },
                    },
                ],
            },
            sort_keys=False,
        )
    )

    print("[smoke] running merge_datasets.py")
    rc = subprocess.call(
        [sys.executable, "tools/merge_datasets.py", "--config", str(SMOKE_CONFIG)],
        cwd=ROOT,
    )
    if rc != 0:
        print("[smoke] merge_datasets.py failed")
        return rc

    merged_yaml = PROCESSED_ROOT / "data.yaml"
    if not merged_yaml.exists():
        print(f"[smoke] expected merged data.yaml at {merged_yaml}")
        return 1
    train_imgs = list((PROCESSED_ROOT / "train" / "images").iterdir())
    valid_imgs = list((PROCESSED_ROOT / "valid" / "images").iterdir())
    print(f"[smoke] merged: {len(train_imgs)} train images, {len(valid_imgs)} valid images")
    if len(train_imgs) == 0 or len(valid_imgs) == 0:
        print("[smoke] merged dataset is empty; merge logic is broken")
        return 1

    print("[smoke] running model.val via Python API against the merged dataset")
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[smoke] ultralytics not importable")
        return 1
    try:
        m = YOLO(str(ROOT / "yolov8n.pt"))
        m.val(data=str(merged_yaml.resolve()), imgsz=320, verbose=False, plots=False)
    except Exception as exc:
        print(f"[smoke] model.val failed: {exc!r}")
        return 1
    print("[smoke] model.val completed without error")

    print("[smoke] cleaning up smoke artefacts")
    shutil.rmtree(RAW_ROOT, ignore_errors=True)
    shutil.rmtree(PROCESSED_ROOT, ignore_errors=True)
    SMOKE_CONFIG.unlink(missing_ok=True)
    runs_smoke = ROOT / "runs"
    if runs_smoke.exists():
        shutil.rmtree(runs_smoke, ignore_errors=True)

    print("[smoke] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
