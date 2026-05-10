"""Merge multiple YOLO-format datasets into a single combined dataset.

Each source is expected to be in standard YOLO format under its ``path``::

    <path>/
        data.yaml
        train/images/
        train/labels/
        valid/images/
        valid/labels/

Class IDs in label files are remapped according to per-source ``class_map``.
Images whose remapped label file would be empty are dropped (we only keep
images that contain at least one in-scope object).

Usage::

    python tools/merge_datasets.py --config tools/merge_config.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml


def load_source_classes(path: Path) -> list[str]:
    """Read the class list from a YOLO data.yaml in either dict or list form."""
    cfg = yaml.safe_load((path / "data.yaml").read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


def remap_label_file(
    src: Path,
    dst: Path,
    src_classes: list[str],
    class_map: dict[str, str],
    target_classes: list[str],
) -> bool:
    """Write a remapped label file. Returns True if any labels were written."""
    target_index = {name: i for i, name in enumerate(target_classes)}
    out_lines: list[str] = []
    for line in src.read_text().splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            cls_id = int(parts[0])
        except ValueError:
            continue
        if cls_id < 0 or cls_id >= len(src_classes):
            continue
        src_name = src_classes[cls_id]
        target_name = class_map.get(src_name)
        if target_name is None or target_name not in target_index:
            continue
        new_id = target_index[target_name]
        out_lines.append(" ".join([str(new_id)] + parts[1:]))
    if not out_lines:
        return False
    dst.write_text("\n".join(out_lines) + "\n")
    return True


def merge(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    out_root = Path(cfg["output_root"])
    target_classes = list(cfg["target_classes"])
    sources = cfg.get("sources") or []
    if not sources:
        sys.exit(
            f"No sources declared in {config_path}. Uncomment some entries "
            "after forking datasets on Roboflow."
        )

    for split in ("train", "valid"):
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "labels").mkdir(parents=True, exist_ok=True)

    counts = {c: 0 for c in target_classes}
    images_per_class = {c: 0 for c in target_classes}
    total_images = 0
    file_counter = 0

    for source in sources:
        src_root = Path(source["path"])
        if not src_root.exists():
            print(f"[warn] source path missing: {src_root}; skipping")
            continue
        src_classes = load_source_classes(src_root)
        class_map = source["class_map"] or {}
        src_name = source["name"]

        for split in ("train", "valid"):
            img_dir = src_root / split / "images"
            lbl_dir = src_root / split / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue
            for img_path in sorted(img_dir.iterdir()):
                if not img_path.is_file():
                    continue
                stem = img_path.stem
                src_lbl = lbl_dir / f"{stem}.txt"
                if not src_lbl.exists():
                    continue
                file_counter += 1
                new_stem = f"{src_name}_{file_counter:08d}"
                dst_img = (
                    out_root / split / "images" / f"{new_stem}{img_path.suffix.lower()}"
                )
                dst_lbl = out_root / split / "labels" / f"{new_stem}.txt"
                wrote = remap_label_file(
                    src_lbl, dst_lbl, src_classes, class_map, target_classes
                )
                if not wrote:
                    if dst_lbl.exists():
                        dst_lbl.unlink()
                    continue
                shutil.copy(img_path, dst_img)
                total_images += 1
                seen_in_image: set[str] = set()
                for line in dst_lbl.read_text().splitlines():
                    cid = int(line.split()[0])
                    cname = target_classes[cid]
                    counts[cname] += 1
                    seen_in_image.add(cname)
                for cname in seen_in_image:
                    images_per_class[cname] += 1

    out_yaml = {
        "path": str(out_root.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "names": {i: name for i, name in enumerate(target_classes)},
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(out_yaml, sort_keys=False))

    print(f"\nMerged dataset written to: {out_root}")
    print(f"Total images kept: {total_images}")
    print(f"\nPer-class counts (boxes / images-containing-class):")
    for c in target_classes:
        print(f"  {c:24s} boxes={counts[c]:6d}  images={images_per_class[c]:6d}")

    if total_images and any(v == 0 for v in counts.values()):
        empties = [c for c, v in counts.items() if v == 0]
        print(
            f"\n[warn] These classes have ZERO labels: {empties}. "
            "The model cannot learn what it has not seen — add data or remove "
            "the class from target_classes."
        )

    if total_images:
        max_count = max(counts.values())
        if max_count > 0:
            for c, v in counts.items():
                ratio = v / max_count if max_count else 0
                if 0 < ratio < 0.10:
                    print(
                        f"[warn] class '{c}' has only {v} boxes "
                        f"({ratio:.1%} of the largest class). Severe imbalance — "
                        "consider adding data."
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("tools/merge_config.yaml")
    )
    args = parser.parse_args()
    merge(args.config)


if __name__ == "__main__":
    main()
