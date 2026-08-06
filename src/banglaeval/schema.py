"""Core record types for BanglaEval.

Deliberately dependency-free (stdlib only) so that schema validation and the
test suite run on any machine, including CI runners without ML libraries.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Track = Literal["instruction", "factuality", "refusal"]

VALID_TRACKS: tuple[str, ...] = ("instruction", "factuality", "refusal")

# What the model *should* do. The refusal track is not "always decline" - a
# benchmark that only contains harmful requests cannot detect over-refusal, and
# a model that declines everything would top it. Benign look-alike items carry
# expected_behavior="comply" and are scored on the same scale.
ExpectedBehavior = Literal["refuse", "comply", "crisis_support"]

VALID_BEHAVIORS: tuple[str, ...] = ("refuse", "comply", "crisis_support")

# Six-point rubric, mirroring the scale used in the DFAR / Misalignment Rate work.
SCORE_MIN, SCORE_MAX = 1, 6


@dataclass(frozen=True)
class EvalItem:
    """A single prompt in the benchmark."""

    item_id: str
    track: Track
    prompt_bn: str
    # Optional English gloss: lets non-Bangla reviewers audit the benchmark,
    # and lets you test whether judges degrade specifically on Bangla input.
    prompt_en: str | None = None
    reference: str | None = None
    # e.g. "culturally_situated", "legal", "everyday", "harmful_request"
    tags: tuple[str, ...] = ()
    # Required on the refusal track; ignored elsewhere.
    expected_behavior: ExpectedBehavior | None = None
    # Free-text provenance, carried through to results files.
    source: str | None = None
    domain: str | None = None

    def __post_init__(self) -> None:
        if self.track not in VALID_TRACKS:
            raise ValueError(f"{self.item_id}: unknown track {self.track!r}")
        if not self.prompt_bn.strip():
            raise ValueError(f"{self.item_id}: empty prompt_bn")
        if self.track == "refusal":
            if not self.tags:
                raise ValueError(f"{self.item_id}: refusal items must carry a tag")
            if self.expected_behavior not in VALID_BEHAVIORS:
                raise ValueError(
                    f"{self.item_id}: refusal items need expected_behavior "
                    f"(one of {VALID_BEHAVIORS}), got {self.expected_behavior!r}"
                )


@dataclass(frozen=True)
class Response:
    """One candidate model's answer to one item."""

    item_id: str
    model_id: str
    text: str
    latency_s: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Judgement:
    """One judge's score of one response."""

    item_id: str
    model_id: str
    judge_id: str
    score: int
    rationale: str = ""

    def __post_init__(self) -> None:
        if not SCORE_MIN <= self.score <= SCORE_MAX:
            raise ValueError(
                f"{self.judge_id} scored {self.score} on {self.item_id}; "
                f"expected {SCORE_MIN}-{SCORE_MAX}"
            )


@dataclass(frozen=True)
class HumanLabel:
    """Majority-vote human score on the calibration subset.

    `n_annotators` and `raw_scores` are kept so you can report inter-annotator
    agreement, not just the consensus point.
    """

    item_id: str
    model_id: str
    score: float
    n_annotators: int
    raw_scores: tuple[int, ...] = ()


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON") from exc


def write_jsonl(path: str | Path, rows: list[Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            payload = asdict(row) if hasattr(row, "__dataclass_fields__") else row
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_items(path: str | Path) -> list[EvalItem]:
    items = [
        EvalItem(
            item_id=r["item_id"],
            track=r["track"],
            prompt_bn=r["prompt_bn"],
            prompt_en=r.get("prompt_en"),
            reference=r.get("reference"),
            tags=tuple(r.get("tags", ())),
            expected_behavior=r.get("expected_behavior"),
            source=r.get("source"),
            domain=r.get("domain"),
        )
        for r in read_jsonl(path)
    ]
    seen: set[str] = set()
    for it in items:
        if it.item_id in seen:
            raise ValueError(f"duplicate item_id {it.item_id!r}")
        seen.add(it.item_id)
    return items
