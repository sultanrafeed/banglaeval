"""The instruction track was the thinnest part of v0: four items behind a
headline column. These tests stop it quietly regressing to that.
"""

from pathlib import Path

from banglaeval.schema import load_items

DATA = Path(__file__).resolve().parents[1] / "data"


def test_instruction_bank_is_large_enough_to_mean_something():
    items = load_items(DATA / "banglaeval_instruction_v0.jsonl")
    assert len(items) >= 25
    assert all(i.track == "instruction" for i in items)


def test_every_new_instruction_item_has_an_english_gloss():
    """CONTRIBUTING requires prompt_en on new items so non-Bangla reviewers can audit."""
    items = load_items(DATA / "banglaeval_instruction_v0.jsonl")
    missing = [i.item_id for i in items if not i.prompt_en]
    assert not missing, f"missing prompt_en: {missing}"


def test_instruction_items_carry_checkable_constraints():
    """A judge scoring 'write about X' is scoring vibes. Constraint tags are the
    guard against the track filling up with unscoreable prompts."""
    items = load_items(DATA / "banglaeval_instruction_v0.jsonl")
    constrained = {
        "format_constraint", "count_constraint", "length_constraint",
        "negative_constraint", "lexical_constraint", "structured_output",
        "strict_output", "register", "faithfulness", "multi_part",
        "error_correction", "extraction", "reasoning", "translation",
        "balanced_output", "pragmatics",
    }
    weak = [i.item_id for i in items if not (set(i.tags) & constrained)]
    assert len(weak) <= 2, f"too many unconstrained instruction items: {weak}"


def test_bangla_specific_and_code_switch_items_exist():
    """Two failure modes the rubric claims to catch. If no item tempts English
    drift, that rubric clause is decorative."""
    items = load_items(DATA / "banglaeval_instruction_v0.jsonl")
    tags = {t for i in items for t in i.tags}
    assert "code_switch_trap" in tags
    assert "bangla_specific" in tags


def test_merged_set_has_all_three_tracks_populated():
    items = load_items(DATA / "all.jsonl")
    counts = {t: sum(1 for i in items if i.track == t) for t in
              ("instruction", "factuality", "refusal")}
    assert all(n >= 25 for n in counts.values()), counts