"""Stage 3: turn raw judgements into a leaderboard plus reliability statistics.

The leaderboard is the thing people look at. The reliability block is the thing
that makes the project credible: it reports how much each judge should be
trusted, rather than assuming the average of several judges is meaningful.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schema import load_items, read_jsonl


# --------------------------------------------------------------------------
# statistics (numpy-free so the test suite has zero dependencies)
# --------------------------------------------------------------------------
def _rank(values: list[float]) -> list[float]:
    """Average ranks, ties shared."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation. None when undefined (n < 3 or zero variance)."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _rank(xs), _rank(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def bootstrap_ci(
    values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot)
    )
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return (round(lo, 3), round(hi, 3))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def aggregate(
    items_path: str | Path,
    judgements_path: str | Path,
    human_path: str | Path | None = None,
) -> dict[str, Any]:
    track_of = {it.item_id: it.track for it in load_items(items_path)}
    judgements = list(read_jsonl(judgements_path))

    # model -> judge -> track -> [scores]
    buckets: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for j in judgements:
        track = track_of.get(j["item_id"])
        if track is None:
            continue
        buckets[j["model_id"]][j["judge_id"]][track].append(float(j["score"]))

    judges = sorted({j["judge_id"] for j in judgements})
    tracks = ("instruction", "factuality", "refusal")

    leaderboard: list[dict[str, Any]] = []
    for model_id, by_judge in buckets.items():
        row: dict[str, Any] = {"model_id": model_id}
        per_track_overall: list[float] = []
        for track in tracks:
            # Average across judges, giving each judge equal weight.
            judge_means = [
                mean(by_judge[jid][track]) for jid in judges if by_judge[jid][track]
            ]
            if judge_means:
                row[track] = round(mean(judge_means), 3)
                per_track_overall.append(row[track])
            else:
                row[track] = None
        row["overall"] = round(mean(per_track_overall), 3) if per_track_overall else None

        flat = [s for jid in judges for t in tracks for s in by_judge[jid][t]]
        row["n_judgements"] = len(flat)
        row["ci95"] = bootstrap_ci(flat)
        # Spread across judges on the same model: high spread = fragile ranking.
        judge_overalls = [
            mean([s for t in tracks for s in by_judge[jid][t]])
            for jid in judges
            if any(by_judge[jid][t] for t in tracks)
        ]
        row["judge_spread"] = (
            round(max(judge_overalls) - min(judge_overalls), 3)
            if len(judge_overalls) > 1
            else 0.0
        )
        leaderboard.append(row)

    leaderboard.sort(key=lambda r: (r["overall"] is None, -(r["overall"] or 0)))
    for rank, row in enumerate(leaderboard, 1):
        row["rank"] = rank

    report: dict[str, Any] = {
        "leaderboard": leaderboard,
        "judges": judges,
        "n_judgements": len(judgements),
        "reliability": _reliability(buckets, judges, tracks, human_path),
    }
    return report


def _reliability(
    buckets: dict[str, dict[str, dict[str, list[float]]]],
    judges: list[str],
    tracks: tuple[str, ...],
    human_path: str | Path | None,
) -> dict[str, Any]:
    """Inter-judge agreement, and agreement with humans where available."""
    models = sorted(buckets)
    judge_model_mean: dict[str, dict[str, float]] = {
        jid: {
            m: mean([s for t in tracks for s in buckets[m][jid][t]])
            for m in models
            if any(buckets[m][jid][t] for t in tracks)
        }
        for jid in judges
    }

    pairwise: dict[str, float | None] = {}
    for a_i, a in enumerate(judges):
        for b in judges[a_i + 1 :]:
            shared = sorted(set(judge_model_mean[a]) & set(judge_model_mean[b]))
            if len(shared) >= 3:
                pairwise[f"{a}|{b}"] = spearman(
                    [judge_model_mean[a][m] for m in shared],
                    [judge_model_mean[b][m] for m in shared],
                )

    out: dict[str, Any] = {"inter_judge_spearman": pairwise}

    if human_path and Path(human_path).exists():
        human_rows = list(read_jsonl(human_path))
        human_by_model: dict[str, list[float]] = defaultdict(list)
        for r in human_rows:
            human_by_model[r["model_id"]].append(float(r["score"]))
        human_mean = {m: mean(v) for m, v in human_by_model.items()}

        vs_human: dict[str, float | None] = {}
        for jid in judges:
            shared = sorted(set(judge_model_mean[jid]) & set(human_mean))
            if len(shared) >= 3:
                vs_human[jid] = spearman(
                    [judge_model_mean[jid][m] for m in shared],
                    [human_mean[m] for m in shared],
                )
        out["judge_vs_human_spearman"] = vs_human
        out["human_calibration_n"] = len(human_rows)

    return out


def write_report(report: dict[str, Any], out_path: str | Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
