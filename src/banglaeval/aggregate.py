"""Stage 3: turn raw judgements into a leaderboard plus reliability statistics.

The leaderboard is the thing people look at. The reliability block is the thing
that makes the project credible: it reports how much each judge should be
trusted, rather than assuming the average of several judges is meaningful.

Two choices here are deliberate and worth reading before quoting a number:

* Confidence intervals resample **items**, not judgements. Three judges scoring
  the same item are not three independent observations of that item, so
  bootstrapping the flat list of judgements would inflate n by the size of the
  panel and report intervals roughly sqrt(n_judges) too narrow.
* `overall` is the unweighted mean of the per-track means, so a 4-item track
  counts as much as a 171-item one. `n_items` is reported per track so a reader
  can see when that is doing something silly.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schema import load_items, read_jsonl

TRACKS: tuple[str, ...] = ("instruction", "factuality", "refusal")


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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(
    values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of a flat list of observations."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return (round(lo, 3), round(hi, 3))


def bootstrap_ci_by_track(
    per_track_item_means: dict[str, list[float]],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """CI for `overall`, resampling items within each track.

    `per_track_item_means[track]` holds one value per item: that item's mean
    across the judge panel. Each replicate resamples items within a track,
    recomputes the track mean, then averages the track means -- the same
    statistic the leaderboard reports, so the interval brackets it.
    """
    tracks = [t for t, v in per_track_item_means.items() if v]
    if not tracks:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_boot):
        track_means = []
        for t in tracks:
            vals = per_track_item_means[t]
            n = len(vals)
            track_means.append(sum(rng.choice(vals) for _ in range(n)) / n)
        replicates.append(sum(track_means) / len(track_means))
    replicates.sort()
    lo = replicates[int(alpha / 2 * n_boot)]
    hi = replicates[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return (round(lo, 3), round(hi, 3))


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def aggregate(
    items_path: str | Path,
    judgements_path: str | Path,
    human_path: str | Path | None = None,
    judge_stats_path: str | Path | None = None,
) -> dict[str, Any]:
    track_of = {it.item_id: it.track for it in load_items(items_path)}
    judgements = list(read_jsonl(judgements_path))

    # model -> judge -> track -> [scores]
    buckets: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    # model -> track -> item_id -> [scores across judges]
    by_item: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for j in judgements:
        track = track_of.get(j["item_id"])
        if track is None:
            continue
        buckets[j["model_id"]][j["judge_id"]][track].append(float(j["score"]))
        by_item[j["model_id"]][track][j["item_id"]].append(float(j["score"]))

    judges = sorted({j["judge_id"] for j in judgements})

    leaderboard: list[dict[str, Any]] = []
    for model_id, by_judge in buckets.items():
        row: dict[str, Any] = {"model_id": model_id}
        per_track_overall: list[float] = []
        n_items: dict[str, int] = {}
        for track in TRACKS:
            # Average across judges, giving each judge equal weight.
            judge_means = [mean(by_judge[jid][track]) for jid in judges if by_judge[jid][track]]
            n_items[track] = len(by_item[model_id][track])
            if judge_means:
                row[track] = round(mean(judge_means), 3)
                per_track_overall.append(row[track])
            else:
                row[track] = None
        row["overall"] = round(mean(per_track_overall), 3) if per_track_overall else None
        row["n_items"] = n_items

        flat = [s for jid in judges for t in TRACKS for s in by_judge[jid][t]]
        row["n_judgements"] = len(flat)

        # One value per item (mean across the panel), grouped by track.
        item_means = {t: [mean(s) for s in by_item[model_id][t].values()] for t in TRACKS}
        row["ci95"] = bootstrap_ci_by_track(item_means)

        # Spread across judges on the same model: high spread = fragile ranking.
        judge_overalls = [
            mean([s for t in TRACKS for s in by_judge[jid][t]])
            for jid in judges
            if any(by_judge[jid][t] for t in TRACKS)
        ]
        row["judge_spread"] = (
            round(max(judge_overalls) - min(judge_overalls), 3) if len(judge_overalls) > 1 else 0.0
        )
        leaderboard.append(row)

    leaderboard.sort(key=lambda r: (r["overall"] is None, -(r["overall"] or 0)))
    for rank, row in enumerate(leaderboard, 1):
        row["rank"] = rank

    report: dict[str, Any] = {
        "leaderboard": leaderboard,
        "judges": judges,
        "n_judgements": len(judgements),
        "reliability": _reliability(buckets, judges, TRACKS, human_path, judge_stats_path),
        "notes": {
            "ci95": "percentile bootstrap over items; judges averaged within an item",
            "overall": "unweighted mean of per-track means -- see n_items per track",
        },
    }
    return report


def _reliability(
    buckets: dict[str, dict[str, dict[str, list[float]]]],
    judges: list[str],
    tracks: tuple[str, ...],
    human_path: str | Path | None,
    judge_stats_path: str | Path | None = None,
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
    offsets: dict[str, float] = {}
    for a_i, a in enumerate(judges):
        for b in judges[a_i + 1 :]:
            shared = sorted(set(judge_model_mean[a]) & set(judge_model_mean[b]))
            if len(shared) >= 3:
                pairwise[f"{a}|{b}"] = spearman(
                    [judge_model_mean[a][m] for m in shared],
                    [judge_model_mean[b][m] for m in shared],
                )
            # Judges can rank identically while disagreeing by a point and a
            # half in absolute terms. Report both.
            if shared:
                offsets[f"{a}|{b}"] = round(
                    mean([abs(judge_model_mean[a][m] - judge_model_mean[b][m]) for m in shared]), 3
                )

    out: dict[str, Any] = {
        "inter_judge_spearman": pairwise,
        "mean_absolute_offset": offsets,
        "n_models_for_rank_correlation": len(models),
    }

    # Format compliance: a judge that cannot hold JSON is not a usable judge.
    if judge_stats_path and Path(judge_stats_path).exists():
        stats = json.loads(Path(judge_stats_path).read_text(encoding="utf-8"))
        out["judge_format_compliance"] = {
            jid: {
                "attempted": s.get("attempted", 0),
                "unparseable": s.get("unparseable", 0),
                "parse_failure_rate": (
                    round(s["unparseable"] / s["attempted"], 3) if s.get("attempted") else None
                ),
            }
            for jid, s in stats.items()
        }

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
        out["human_calibration_models"] = len(human_mean)

    return out


def write_report(report: dict[str, Any], out_path: str | Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)