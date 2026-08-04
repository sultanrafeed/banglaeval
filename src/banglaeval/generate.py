"""Stage 1: candidate models answer the benchmark items.

Resumable by design. Kaggle sessions die at 9 hours (and sometimes sooner), so
every response is appended to disk immediately and already-completed
(item_id, model_id) pairs are skipped on restart.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .providers import build_backend
from .schema import EvalItem, Response, load_items, read_jsonl


def _completed(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(r["item_id"], r["model_id"]) for r in read_jsonl(path)}


def run_generation(
    items_path: str | Path,
    model_spec: dict[str, Any],
    out_path: str | Path,
    limit: int | None = None,
) -> int:
    items: list[EvalItem] = load_items(items_path)
    if limit:
        items = items[:limit]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _completed(out_path)

    backend = build_backend(model_spec)
    model_id = model_spec["model_id"]
    written = 0

    with open(out_path, "a", encoding="utf-8") as fh:
        for i, item in enumerate(items, 1):
            if (item.item_id, model_id) in done:
                continue
            try:
                text, latency, usage = backend.generate(item.prompt_bn)
            except Exception as exc:  # noqa: BLE001 - one bad item must not kill a run
                print(f"  ! {item.item_id} failed: {type(exc).__name__}: {exc}")
                continue
            row = Response(
                item_id=item.item_id,
                model_id=model_id,
                text=text,
                latency_s=round(latency, 3),
                usage=usage,
            )
            fh.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
            fh.flush()  # survive a killed session
            written += 1
            if i % 10 == 0:
                print(f"  {model_id}: {i}/{len(items)}")

    print(f"{model_id}: wrote {written} new responses -> {out_path}")
    return written
