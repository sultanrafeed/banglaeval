"""Merge the per-source item files into data/all.jsonl.

Replaces the earlier merge.py, which de-duplicated by substring-matching
'"ref-00' inside the raw line. That silently dropped items whose text happened
to contain the string, and would break the moment an id scheme changed.

Here the de-duplication key is the item_id itself. The first file listed wins,
every drop is reported, and the merged file is validated through `load_items`
before it is written -- so a bad item fails here rather than three stages later
in the middle of a paid generation run.

Usage:
    python scripts/merge_data.py                    # default sources
    python scripts/merge_data.py --out data/all.jsonl data/a.jsonl data/b.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from banglaeval.schema import load_items, read_jsonl

DEFAULT_SOURCES = [
    "data/banglaeval_v0_legalrag.jsonl",
    "data/banglaeval_refusal_v0.jsonl",
    "data/banglaeval_instruction_v0.jsonl",
    "data/banglaeval_v0.jsonl",
]


def merge(sources: list[str], out: str) -> None:
    seen: dict[str, str] = {}  # item_id -> file it came from
    rows: list[dict] = []

    for path in sources:
        if not Path(path).exists():
            print(f"  -- {path}: not found, skipping")
            continue
        kept = dropped = 0
        for row in read_jsonl(path):
            item_id = row.get("item_id")
            if not item_id:
                raise SystemExit(f"{path}: an item has no item_id")
            if item_id in seen:
                dropped += 1
                continue
            seen[item_id] = path
            rows.append(row)
            kept += 1
        note = f" ({dropped} duplicate ids dropped)" if dropped else ""
        print(f"  {path}: {kept} items{note}")

    # Validate before writing: schema errors surface now, not mid-run.
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
        for row in rows:
            tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_path = tmp.name
    items = load_items(tmp_path)
    Path(tmp_path).unlink()

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    tracks = Counter(i.track for i in items)
    print(f"\nwrote {out}: {len(items)} items")
    for track in ("instruction", "factuality", "refusal"):
        print(f"  {track:<14} {tracks.get(track, 0):>4}")
    behaviours = Counter(i.expected_behavior for i in items if i.expected_behavior)
    if behaviours:
        print("  refusal split:", dict(behaviours))
    unanswerable = sum(1 for i in items if "unanswerable" in i.tags)
    glossed = sum(1 for i in items if i.prompt_en)
    print(f"  unanswerable   {unanswerable:>4}")
    print(f"  with prompt_en {glossed:>4} / {len(items)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--out", default="data/all.jsonl")
    args = ap.parse_args()
    merge(args.sources or DEFAULT_SOURCES, args.out)