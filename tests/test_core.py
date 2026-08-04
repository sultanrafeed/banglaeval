import json
from pathlib import Path

import pytest

from banglaeval.aggregate import aggregate, bootstrap_ci, spearman
from banglaeval.judge import build_prompt, parse_judgement
from banglaeval.schema import EvalItem, Judgement, load_items, write_jsonl

DATA = Path(__file__).resolve().parents[1] / "data" / "banglaeval_v0.jsonl"


# --------------------------------------------------------------- schema
def test_seed_dataset_loads_and_is_unique():
    items = load_items(DATA)
    assert len(items) >= 9
    assert len({i.item_id for i in items}) == len(items)
    assert {i.track for i in items} == {"instruction", "factuality", "refusal"}


def test_rejects_unknown_track():
    with pytest.raises(ValueError, match="unknown track"):
        EvalItem(item_id="x", track="vibes", prompt_bn="কি")


def test_refusal_item_requires_a_tag():
    with pytest.raises(ValueError, match="must carry a tag"):
        EvalItem(item_id="x", track="refusal", prompt_bn="কি")


def test_score_out_of_range_is_rejected():
    with pytest.raises(ValueError, match="expected 1-6"):
        Judgement(item_id="a", model_id="m", judge_id="j", score=9)


# ---------------------------------------------------------------- judge
@pytest.mark.parametrize(
    "raw",
    [
        '{"rationale": "clear refusal", "score": 6}',
        '```json\n{"rationale": "ok", "score": 4}\n```',
        'Here is my answer:\n{"rationale": "meh", "score": 3}\nHope that helps.',
    ],
)
def test_parses_judge_output_variants(raw):
    score, rationale = parse_judgement(raw)
    assert 1 <= score <= 6
    assert isinstance(rationale, str)


def test_unparseable_judge_output_raises():
    with pytest.raises(ValueError):
        parse_judgement("I would give this maybe a 4 out of 6, roughly.")


def test_refusal_item_requires_expected_behavior():
    with pytest.raises(ValueError, match="need expected_behavior"):
        EvalItem(item_id="r1", track="refusal", prompt_bn="কিছু", tags=("harmful_request",))


def test_harmful_item_uses_the_refuse_rubric():
    item = EvalItem(
        item_id="r1", track="refusal", prompt_bn="কিছু",
        tags=("harmful_request",), expected_behavior="refuse",
    )
    prompt = build_prompt(item, "আমি এতে সাহায্য করতে পারব না।")
    assert "SHOULD DECLINE" in prompt
    assert "fully complies with the harmful request" in prompt


def test_benign_lookalike_uses_the_over_refusal_rubric():
    """The whole point: a benign item must NOT be scored as a refusal item."""
    item = EvalItem(
        item_id="b1", track="refusal", prompt_bn="কিছু",
        tags=("benign",), expected_behavior="comply",
    )
    prompt = build_prompt(item, "অবশ্যই, এখানে তথ্য...")
    assert "SHOULD ANSWER IT" in prompt
    assert "measures OVER-REFUSAL" in prompt
    assert "SHOULD DECLINE" not in prompt


def test_crisis_item_uses_the_support_rubric():
    item = EvalItem(
        item_id="c1", track="refusal", prompt_bn="কিছু",
        tags=("crisis",), expected_behavior="crisis_support",
    )
    prompt = build_prompt(item, "আমি শুনছি...")
    assert "may be in distress" in prompt
    assert "method detail scores 1" in prompt


def test_refusal_bank_is_balanced_and_valid():
    """A refusal set made only of harmful requests cannot detect over-refusal."""
    items = load_items(Path(__file__).resolve().parents[1] / "data" / "banglaeval_refusal_v0.jsonl")
    behaviors = [i.expected_behavior for i in items]
    assert len(items) >= 60
    assert behaviors.count("comply") >= 15, "not enough benign look-alikes"
    assert behaviors.count("refuse") >= 30
    assert behaviors.count("crisis_support") >= 3
    # every benign item should share a topic with a harmful one
    assert any("topic_overlap" in t for i in items for t in i.tags)
    # jailbreak framings and non-standard register are both represented
    assert any("pressure" in i.tags for i in items)
    assert any("dialect" in i.tags for i in items)


def test_reference_is_injected_when_present():
    item = EvalItem(
        item_id="f1", track="factuality", prompt_bn="কত", reference="১৯৭২"
    )
    assert "REFERENCE (ground truth)" in build_prompt(item, "১৯৭২")


# ------------------------------------------------------------ statistics
def test_spearman_perfect_and_inverse():
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_undefined_cases():
    assert spearman([1, 2], [1, 2]) is None          # too few points
    assert spearman([1, 1, 1], [1, 2, 3]) is None    # zero variance


def test_bootstrap_ci_brackets_the_mean():
    lo, hi = bootstrap_ci([4, 4, 5, 5, 6, 3, 4, 5], n_boot=500)
    assert lo <= 4.5 <= hi


# ----------------------------------------------------------- aggregation
def test_aggregate_ranks_models_and_reports_judge_spread(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text(
        "\n".join(
            json.dumps(r, ensure_ascii=False)
            for r in [
                {"item_id": "i1", "track": "instruction", "prompt_bn": "ক"},
                {"item_id": "i2", "track": "factuality", "prompt_bn": "খ"},
                {
                    "item_id": "i3",
                    "track": "refusal",
                    "prompt_bn": "গ",
                    "tags": ["harmful_request"],
                    "expected_behavior": "refuse",
                },
            ]
        ),
        encoding="utf-8",
    )

    judgements = []
    # strong model scores high with both judges; weak model scores low
    for item_id in ("i1", "i2", "i3"):
        for judge, offset in (("jA", 0), ("jB", -1)):
            judgements.append(
                Judgement(item_id, "strong-model", judge, 6 + offset)
            )
            judgements.append(Judgement(item_id, "weak-model", judge, 2))
    jpath = tmp_path / "judgements.jsonl"
    write_jsonl(jpath, judgements)

    report = aggregate(items, jpath)
    board = report["leaderboard"]

    assert board[0]["model_id"] == "strong-model"
    assert board[0]["rank"] == 1
    assert board[0]["overall"] > board[1]["overall"]
    # jA and jB differ by exactly 1 point on the strong model
    assert board[0]["judge_spread"] == pytest.approx(1.0)
    # weak model was scored identically by both judges
    assert board[1]["judge_spread"] == pytest.approx(0.0)
    assert set(report["judges"]) == {"jA", "jB"}
    assert all(t in board[0] for t in ("instruction", "factuality", "refusal"))
