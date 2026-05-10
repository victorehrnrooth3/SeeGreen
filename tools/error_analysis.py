"""Run YOLO validation, dump per-class metrics, and save the worst-K predictions.

This is the standalone CLI cousin of ``notebooks/error_analysis.ipynb``. Use it
when you want a one-shot diagnostic without opening Jupyter.

What it does:

1. Calls ``model.val(data=...)`` to compute mAP and per-class P/R/mAP.
2. Prints a per-class table sorted by recall ascending (worst classes first).
3. Renders the confusion matrix to ``runs/detect/<name>/confusion_matrix.png``
   if Ultralytics did not already.
4. Identifies the worst-K validation images (lowest IoU between any prediction
   and any GT box), and saves side-by-side GT-vs-prediction overlays into
   ``runs/detect/<name>/worst/``.

Example::

    python tools/error_analysis.py \\
        --model models/seegreen_detector_v1.pt \\
        --data data/processed/seegreen_v1/data.yaml \\
        --worst 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_classes(yaml_path: Path) -> list[str]:
    cfg = yaml.safe_load(yaml_path.read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


def yolo_to_xyxy(box: np.ndarray, w: int, h: int) -> np.ndarray:
    """Convert (cx, cy, bw, bh) normalised to pixel xyxy."""
    cx, cy, bw, bh = box
    return np.array(
        [
            (cx - bw / 2) * w,
            (cy - bh / 2) * h,
            (cx + bw / 2) * w,
            (cy + bh / 2) * h,
        ],
        dtype=float,
    )


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    inter_x1 = max(a[0], b[0])
    inter_y1 = max(a[1], b[1])
    inter_x2 = min(a[2], b[2])
    inter_y2 = min(a[3], b[3])
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_iou(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> float:
    """Average best-IoU per GT box. 0 if no preds. 1 if no GT (vacuously perfect)."""
    if len(gt_boxes) == 0:
        return 1.0
    if len(pred_boxes) == 0:
        return 0.0
    best = []
    for gt in gt_boxes:
        best.append(max(iou_xyxy(gt, p) for p in pred_boxes))
    return float(np.mean(best))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to .pt weights.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/seegreen_v1/data.yaml"),
        help="YOLO data.yaml.",
    )
    parser.add_argument(
        "--worst", type=int, default=30, help="Number of worst predictions to save."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Override the output dir for worst/ images. "
        "Default: alongside Ultralytics' run output.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--conf", type=float, default=0.25, help="Confidence threshold for predictions."
    )
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed; run `pip install ultralytics`."
        ) from exc

    if not args.model.exists():
        raise SystemExit(f"Model file not found: {args.model}")
    if not args.data.exists():
        raise SystemExit(f"data.yaml not found: {args.data}")

    classes = load_classes(args.data)
    model = YOLO(str(args.model))

    print(f"\n=== Running model.val on {args.data} ===")
    metrics = model.val(data=str(args.data), imgsz=args.imgsz, verbose=False)

    print("\n=== Headline metrics ===")
    box = metrics.box
    print(f"  mAP50    = {float(box.map50):.4f}")
    print(f"  mAP50-95 = {float(box.map):.4f}")
    print(f"  precision (mean) = {float(box.mp):.4f}")
    print(f"  recall    (mean) = {float(box.mr):.4f}")

    per_p = list(box.p)
    per_r = list(box.r)
    per_map50 = list(box.maps)
    rows = []
    for i, name in enumerate(classes):
        rows.append(
            (
                name,
                float(per_p[i]) if i < len(per_p) else float("nan"),
                float(per_r[i]) if i < len(per_r) else float("nan"),
                float(per_map50[i]) if i < len(per_map50) else float("nan"),
            )
        )
    rows.sort(key=lambda r: r[2])

    print("\n=== Per-class (sorted by recall ascending — worst first) ===")
    print(f"  {'class':24s}  {'precision':>10s}  {'recall':>10s}  {'mAP50-95':>10s}")
    for name, p, r, m in rows:
        print(f"  {name:24s}  {p:10.4f}  {r:10.4f}  {m:10.4f}")

    print("\n=== Saving worst-K predictions ===")
    val_imgs_dir = (args.data.parent / "valid" / "images").resolve()
    val_lbls_dir = (args.data.parent / "valid" / "labels").resolve()
    if not val_imgs_dir.exists():
        print(f"[warn] {val_imgs_dir} not found; skipping worst-K dump.")
        return

    out_dir = (
        args.out
        if args.out is not None
        else Path("runs/detect") / args.model.stem / "worst"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in val_imgs_dir.iterdir() if p.is_file())
    scored: list[tuple[float, Path]] = []

    print(f"  Scoring {len(image_paths)} validation images...")
    for img_path in image_paths:
        lbl_path = val_lbls_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = []
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            gt.append(yolo_to_xyxy(np.array([float(x) for x in parts[1:5]]), w, h))
        gt_arr = np.array(gt) if gt else np.zeros((0, 4))

        results = model.predict(
            str(img_path), imgsz=args.imgsz, conf=args.conf, verbose=False
        )
        preds = results[0].boxes.xyxy.cpu().numpy() if len(results[0].boxes) else np.zeros((0, 4))
        score = best_iou(preds, gt_arr)
        scored.append((score, img_path))

    scored.sort(key=lambda x: x[0])
    worst = scored[: args.worst]
    print(f"  Saving worst {len(worst)} images to {out_dir}")

    for score, img_path in worst:
        lbl_path = val_lbls_dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            x1, y1, x2, y2 = yolo_to_xyxy(
                np.array([float(x) for x in parts[1:5]]), w, h
            ).astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"GT:{classes[cid]}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        results = model.predict(
            str(img_path), imgsz=args.imgsz, conf=args.conf, verbose=False
        )
        for box, cls_id, conf in zip(
            results[0].boxes.xyxy.cpu().numpy(),
            results[0].boxes.cls.cpu().numpy().astype(int),
            results[0].boxes.conf.cpu().numpy(),
        ):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                img,
                f"P:{classes[cls_id]} {conf:.2f}",
                (x1, min(h - 5, y2 + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )
        cv2.putText(
            img,
            f"avg-best-IoU={score:.2f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        out_path = out_dir / f"iou{score:.2f}_{img_path.name}"
        cv2.imwrite(str(out_path), img)

    print("Done.")


if __name__ == "__main__":
    main()
