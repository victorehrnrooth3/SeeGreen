"""Download all Phase 1 source datasets from Roboflow into ``data/raw/``.

Reads the same ``tools/merge_config.yaml`` that ``merge_datasets.py`` reads, so
there is exactly one place to declare your source datasets. Each source row
needs:

    sources:
      - name: my_local_dir_name
        path: data/raw/my_local_dir_name      # output location
        roboflow:
            workspace: workspace-slug
            project: project-slug
            version: 3
            format: yolov8                    # default; override if needed
        class_map:
            ...

The ``roboflow`` block is optional. Sources without it are skipped (use case:
you placed a non-Roboflow dataset at ``path`` manually).

Requires ``ROBOFLOW_API_KEY`` in ``.env`` (see ``.env.example``).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("tools/merge_config.yaml"),
        help="Path to merge_config.yaml (read for the sources list).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the target directory already exists.",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit(
            "ROBOFLOW_API_KEY is not set. Copy .env.example to .env and put "
            "your key there. Get the key from your Roboflow workspace settings."
        )

    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit(
            "The 'roboflow' package is not installed. Run:\n"
            "    pip install roboflow python-dotenv"
        )

    cfg = yaml.safe_load(args.config.read_text())
    sources = cfg.get("sources", [])
    if not sources:
        sys.exit(f"No sources declared in {args.config}.")

    rf = Roboflow(api_key=api_key)

    downloaded = 0
    skipped = 0
    for src in sources:
        name = src["name"]
        out_dir = Path(src["path"])
        rf_block = src.get("roboflow")
        if rf_block is None:
            print(f"[skip] {name}: no 'roboflow' block; assuming manual data at {out_dir}")
            skipped += 1
            continue

        if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
            print(f"[skip] {name}: already present at {out_dir}; use --force to re-download")
            skipped += 1
            continue

        workspace = rf_block["workspace"]
        project = rf_block["project"]
        version = int(rf_block["version"])
        fmt = rf_block.get("format", "yolov8")

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[fetch] {name}: {workspace}/{project} v{version} ({fmt}) -> {out_dir}")
        proj = rf.workspace(workspace).project(project)
        proj.version(version).download(fmt, location=str(out_dir))
        downloaded += 1

    print(f"\nDone. Downloaded {downloaded} source(s); skipped {skipped}.")


if __name__ == "__main__":
    main()
