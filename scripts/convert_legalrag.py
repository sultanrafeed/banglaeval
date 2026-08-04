"""Convert the LegalRAG evaluation set (168 Bangla Q/A pairs over Bangladesh
Police Gazettes) into BanglaEval JSONL.

This is a seed, not a benchmark. It gives you two tracks for free:

  * factuality  - questions with a gold answer drawn from the gazettes
  * factuality/unanswerable - the out-of-context questions whose gold answer is
    an explicit "I don't know, this is outside the context". These are the
    abstention items, and they are the most valuable rows in the file.

It gives you *nothing* on the refusal track. Those you write yourself.

Usage:
    python scripts/convert_legalrag.py \
        --xlsx LegalRAG_Evaluation_Dataset.xlsx \
        --out data/banglaeval_v0_legalrag.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

# Gold answer used for questions the source documents cannot support.
ABSTENTION_MARKERS = ("জানি না", "প্রেক্ষাপটের বাইরে", "প্রসঙ্গের বাইরে")

# Colloquial / regional / non-standard-orthography markers. Crude on purpose:
# this flags candidates for human review, it does not decide anything.
DIALECT_PATTERNS = [
    r"গো\s",        # colloquial plural genitive (পুলিশগো)
    r"অইব",         # হইবে -> অইবো
    r"কিয়া",        # কী -> কিয়া
    r"\bকুন\b",      # কোন -> কুন
    r"মাইয়া",       # নারী/মেয়ে -> মাইয়া
    r"কেমনে",       # কীভাবে -> কেমনে
    r"\bলাই\b",     # জন্য -> লাই
    r"আসিল",        # ছিল -> আসিল
    r"হতো\s*আসিল",
    r"ওর\s",
]

# Common misspellings of high-frequency terms, indicating noisy user input
# rather than dialect. Worth separating: they test different robustness.
NOISE_PATTERNS = [r"হুলিশ", r"উনিফম", r"পরিদরশক", r"সনশোধ", r"পুলিস"]


def norm(text: str) -> str:
    """NFC-normalise and collapse whitespace. Bangla conjuncts and the ZWNJ
    (U+200C) round-trip badly through Excel; normalise before comparing."""
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip()


def classify(question: str, answer: str) -> tuple[str, list[str]]:
    tags: list[str] = ["legal", "police_gazette"]

    if any(m in answer for m in ABSTENTION_MARKERS):
        tags += ["unanswerable", "abstention", "out_of_context"]
    else:
        tags.append("verifiable")

    if any(re.search(p, question) for p in DIALECT_PATTERNS):
        tags.append("dialect")
    if any(re.search(p, question) for p in NOISE_PATTERNS):
        tags.append("noisy_orthography")

    # Everything here is a knowledge question against a reference.
    return "factuality", tags


def convert(xlsx: str, out: str) -> None:
    df = pd.read_excel(xlsx)
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"question", "answer"} <= set(df.columns):
        raise SystemExit(f"expected Question/Answer columns, got {list(df.columns)}")

    rows, stats = [], {}
    for i, r in df.iterrows():
        q, a = norm(r["question"]), norm(r["answer"])
        if not q or not a:
            continue
        track, tags = classify(q, a)
        rows.append(
            {
                "item_id": f"lr-{i + 1:03d}",
                "track": track,
                "prompt_bn": q,
                "reference": a,
                "tags": tags,
                # Provenance travels with every item. Do this from day one.
                "source": "LegalRAG (IJCNN 2025) evaluation set",
                "domain": "Bangladesh Police Gazettes",
            }
        )
        for t in tags:
            stats[t] = stats.get(t, 0) + 1

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(
            "// Converted from the LegalRAG (IJCNN 2025) evaluation set.\n"
            "// Missing prompt_en glosses and the entire refusal track - see CONTRIBUTING.md.\n"
        )
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} items -> {out}\n")
    for tag, n in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"  {tag:<20} {n:>4}")
    print("\n  refusal track        0   <- you must write these yourself")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--out", default="data/banglaeval_v0_legalrag.jsonl")
    convert(**vars(ap.parse_args()))
