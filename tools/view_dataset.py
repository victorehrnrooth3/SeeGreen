"""Show random images with YOLO bounding boxes overlaid.

Use during the manual label spot-check (Phase 1 step 1.9). Press any key for
the next image, ``q`` to quit. Boxes are drawn in green; labels show the class
name and a row counter like ``3/12`` indicating image 3 of 12 boxes in the
file.

Examples::

    # Spot-check 50 random training images of any class:
    python tools/view_dataset.py --limit 50

    # Spot-check only insects:
    python tools/view_dataset.py --cls insect --limit 50

    # Look at the validation set instead:
    python tools/view_dataset.py --split valid --cls flower
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import yaml


def load_classes(yaml_path: Path) -> list[str]:
    cfg = yaml.safe_load(yaml_path.read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


def yolo_box_to_xyxy(box: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    cx, cy, bw, bh = box
    x1 = int((cx - bw / 2) * w)
    y1 = int((cy - bh / 2) * h)
    x2 = int((cx + bw / 2) * w)
    y2 = int((cy + bh / 2) * h)
    return x1, y1, x2, y2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("data/processed/seegreen_v1")
    )
    parser.add_argument("--split", default="train", choices=["train", "valid"])
    parser.add_argument(
        "--cls",
        default=None,
        help="Optional class name filter (only show images containing this class).",
    )
    parser.add_argument(
        "--limit", type=int, default=50, help="Max images to show before exiting."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Optional RNG seed for reproducibility."
    )
    args = parser.parse_args()

    if not args.root.exists():
        sys.exit(f"Dataset root does not exist: {args.root}")
    yaml_path = args.root / "data.yaml"
    if not yaml_path.exists():
        sys.exit(f"data.yaml missing at {yaml_path}; run merge_datasets.py first.")

    classes = load_classes(yaml_path)
    images_dir = args.root / args.split / "images"
    labels_dir = args.root / args.split / "labels"
    if not images_dir.exists():
        sys.exit(f"Images dir missing: {images_dir}")

    cls_filter_id: int | None = None
    if args.cls is not None:
        if args.cls not in classes:
            sys.exit(f"Class '{args.cls}' not in {classes}")
        cls_filter_id = classes.index(args.cls)

    paths = [p for p in images_dir.iterdir() if p.is_file()]
    if args.seed is not None:
        random.seed(args.seed)
    random.shuffle(paths)

    shown = 0
    for img_path in paths:
        if shown >= args.limit:
            break
        lbl = labels_dir / f"{img_path.stem}.txt"
        if not lbl.exists():
            continue
        rows = [r.split() for r in lbl.read_text().splitlines() if r.strip()]
        if cls_filter_id is not None:
            if not any(int(r[0]) == cls_filter_id for r in rows):
                continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for r in rows:
            cid = int(r[0])
            x1, y1, x2, y2 = yolo_box_to_xyxy([float(x) for x in r[1:5]], w, h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                classes[cid],
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        cv2.putText(
            img,
            f"{img_path.name}  ({shown + 1}/{args.limit})",
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        cv2.imshow("seegreen dataset viewer", img)
        shown += 1
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break

    cv2.destroyAllWindows()
    print(f"Shown {shown} image(s).")


if __name__ == "__main__":
    main()
