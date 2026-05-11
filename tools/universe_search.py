"""Search Roboflow Universe for candidate datasets at run time.

This is the *regenerator* that pairs with ``data/FIRST_PASS_SOURCES.md``. The
static markdown is a snapshot; this script returns live results from the
Roboflow Universe REST API (``GET /universe/search``).

Filter syntax supported by the API (passed inline in ``--query``):
    images>500          minimum image count
    stars>=5            minimum star count
    class:bird          must include a class named bird
    model:yolov8        published with a yolov8 export

Examples::

    python tools/universe_search.py --query "insect detection images>500" --top 15
    python tools/universe_search.py --query "mushroom yolov8" --top 10 --json out.json

Note: the SeeGreen coarse class ``bug`` is the union of insects and arachnids.
Roboflow Universe's own catalogue still tags datasets as ``insect`` or
``spider`` separately, so when sourcing candidates for ``bug`` run **both**
queries (``"insect detection"`` and ``"spider detection"``) and union the
results in your shortlist.

Requires ``ROBOFLOW_API_KEY`` in ``.env``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv


SEARCH_URL = "https://api.roboflow.com/universe/search"


def search(api_key: str, query: str, page: int = 0) -> dict:
    params = {"api_key": api_key, "q": query, "page": page}
    r = requests.get(SEARCH_URL, params=params, timeout=30)
    if r.status_code == 401:
        sys.exit("401 from Roboflow: check ROBOFLOW_API_KEY in .env.")
    if r.status_code == 429:
        sys.exit("429 from Roboflow: rate-limited. Wait an hour and retry.")
    r.raise_for_status()
    return r.json()


def format_row(entry: dict) -> str:
    """Render one search hit as a human-readable line."""
    workspace = entry.get("workspace", "?")
    project = entry.get("project") or entry.get("slug") or entry.get("name", "?")
    images = entry.get("images") or entry.get("image_count") or "?"
    stars = entry.get("stars", "?")
    license_ = entry.get("license", "?")
    classes = entry.get("classes") or entry.get("class_names") or []
    if isinstance(classes, list):
        cls_str = ", ".join(classes[:8]) + ("..." if len(classes) > 8 else "")
    else:
        cls_str = str(classes)
    url = entry.get("url") or f"https://universe.roboflow.com/{workspace}/{project}"
    return (
        f"- {workspace}/{project}  "
        f"images={images}  stars={stars}  license={license_}\n"
        f"    {url}\n"
        f"    classes: {cls_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query",
        required=True,
        help="Search query, e.g. \"insect detection images>500\".",
    )
    parser.add_argument("--top", type=int, default=10, help="Max results to print.")
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="If set, dump the raw API response as JSON to this path.",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit(
            "ROBOFLOW_API_KEY not set. Copy .env.example to .env and put your "
            "key in there. Get the key from your Roboflow workspace settings."
        )

    payload = search(api_key, args.query)
    if args.json is not None:
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"Wrote raw response to {args.json}")

    hits = (
        payload.get("results")
        or payload.get("hits")
        or payload.get("data")
        or []
    )
    if not isinstance(hits, list):
        print(
            "[warn] Could not find a list of results in the API response. "
            "Re-run with --json out.json and inspect the raw payload.",
            file=sys.stderr,
        )
        print(json.dumps(payload, indent=2))
        return

    print(f"Query: {args.query!r}")
    print(f"Returned {len(hits)} hit(s); showing top {min(args.top, len(hits))}:\n")
    for entry in hits[: args.top]:
        print(format_row(entry))
        print()


if __name__ == "__main__":
    main()
