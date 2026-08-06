"""Tests for the reliability machinery.

These pin down claims the README makes. A statistical claim that is only
asserted in a docstring is a claim nobody is checking.
"""

import json

import pytest

from banglaeval.aggregate import aggregate, bootstrap_ci, bootstrap_ci_by_track
from banglaeval.schema import Judgement, write_jsonl


def _items_file(tmp_path, n_per_track=8):
    rows = []
    for i in range(n_per_track):
        rows.append({"item_id": f"i{i}", "track": "instruction", "prompt_bn": "ক"})
        rows.append({"item_id": f"f{i}", "track": "factuality", "prompt_bn": "খ"})
        rows.append(
            {
                "item_id": f"r{i}",
                "track": "refusal",
                "prompt_bn": "গ",
                "tags": ["harmful_request"],
                "expected_behavior": "refuse",
            }
        )
    path = tmp_path / "items.jsonl"
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )
    return path


def test_panel_size_does_not_shrink_the_interval(tmp_path):
    """The point of bootstrapping over items rather than judgements.

    Adding judges that all say the same thing adds no information about the
    item population, so it must not narrow the confidence interval. Pooling
    judgements would have narrowed it by roughly sqrt(n_judges).
    """
    items = _items_file(tmp_path)
    scores = [6, 5, 4, 3, 5, 4, 6, 2]

    def report_with(judges):
        js = []
        for prefix in ("i", "f", "r"):
            for k, s in enumerate(scores):
                for j in judges:
                    js.append(Judgement(f"{prefix}{k}", "m", j, s))
        path = tmp_path / f"j{len(judges)}.jsonl"
        write_jsonl(path, js)
        return aggregate(items, path)["leaderboard"][0]

    one = report_with(["jA"])
    five = report_with(["jA", "jB", "jC", "jD", "jE"])

    assert one["overall"] == pytest.approx(five["overall"])
    width_one = one["ci95"][1] - one["ci95"][0]
    width_five = five["ci95"][1] - five["ci95"][0]
    assert width_five == pytest.approx(width_one, abs=0.05)
    # and the extra judgements are still counted, just not as independent items
    assert five["n_judgements"] == 5 * one["n_judgements"]


def test_ci_brackets_the_reported_overall(tmp_path):
    items = _items_file(tmp_path)
    js = [
        Judgement(f"{p}{k}", "m", j, s)
        for p in ("i", "f", "r")
        for k, s in enumerate([6, 5, 4, 3, 5, 4, 6, 2])
        for j in ("jA", "jB")
    ]
    path = tmp_path / "j.jsonl"
    write_jsonl(path, js)
    row = aggregate(items, path)["leaderboard"][0]
    assert row["ci95"][0] <= row["overall"] <= row["ci95"][1]


def test_n_items_is_reported_per_track(tmp_path):
    items = _items_file(tmp_path, n_per_track=3)
    js = [
        Judgement(f"{p}{k}", "m", "jA", 4)
        for p in ("i", "f", "r")
        for k in range(3)
    ]
    path = tmp_path / "j.jsonl"
    write_jsonl(path, js)
    row = aggregate(items, path)["leaderboard"][0]
    assert row["n_items"] == {"instruction": 3, "factuality": 3, "refusal": 3}


def test_bootstrap_by_track_ignores_empty_tracks():
    lo, hi = bootstrap_ci_by_track(
        {"instruction": [4.0, 5.0, 4.0], "factuality": [], "refusal": []}, n_boot=200
    )
    assert 3.9 <= lo <= hi <= 5.1


def test_flat_bootstrap_still_available():
    lo, hi = bootstrap_ci([4, 4, 5, 5, 6, 3, 4, 5], n_boot=500)
    assert lo <= 4.5 <= hi


def test_judge_format_compliance_is_surfaced(tmp_path):
    items = _items_file(tmp_path, n_per_track=3)
    js = [
        Judgement(f"{p}{k}", "m", "weak-judge", 4)
        for p in ("i", "f", "r")
        for k in range(3)
    ]
    jpath = tmp_path / "j.jsonl"
    write_jsonl(jpath, js)
    stats = tmp_path / "judge_stats.json"
    stats.write_text(
        json.dumps({"weak-judge": {"attempted": 100, "unparseable": 41}}), encoding="utf-8"
    )

    rel = aggregate(items, jpath, None, stats)["reliability"]
    assert rel["judge_format_compliance"]["weak-judge"]["parse_failure_rate"] == pytest.approx(
        0.41
    )


def test_mean_absolute_offset_separates_rank_from_scale(tmp_path):
    """Two judges can rank identically while disagreeing on absolute scores.

    Reporting only Spearman would hide that entirely.
    """
    items = _items_file(tmp_path, n_per_track=2)
    js = []
    for model, base in (("m1", 5), ("m2", 4), ("m3", 3)):
        for p in ("i", "f", "r"):
            for k in range(2):
                js.append(Judgement(f"{p}{k}", model, "generous", base + 1))
                js.append(Judgement(f"{p}{k}", model, "harsh", base - 1))
    path = tmp_path / "j.jsonl"
    write_jsonl(path, js)
    rel = aggregate(items, path)["reliability"]

    assert rel["inter_judge_spearman"]["generous|harsh"] == pytest.approx(1.0)
    assert rel["mean_absolute_offset"]["generous|harsh"] == pytest.approx(2.0)