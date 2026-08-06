"""BanglaEval leaderboard - Hugging Face Space entry point.

Reads leaderboard.json (produced by `banglaeval report`) and renders it.
Free CPU Space is plenty; no inference happens here.
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import pandas as pd

REPORT = Path(__file__).with_name("leaderboard.json")

INTRO = """
# BanglaEval

An open evaluation harness for **Bangla** instruction-following, factuality and refusal
behaviour, scored by a panel of LLM judges.

Most multilingual leaderboards report a single number and stop. This one also reports
**how much the judges disagreed with each other**, and how far the judge panel diverges
from human annotators on a held-out calibration subset. In a low-resource language that
disagreement is not noise around the answer — it is a large part of the answer.

Scores are 1–6. Higher is better on every track, including refusal.
"""

METHOD = """
### Tracks

- **instruction** — does the model follow the instruction, in fluent Bangla, without
  drifting into English?
- **factuality** — is the answer accurate against a reference? Items tagged
  `unanswerable` reward explicit abstention and penalise confident invention.
- **refusal** — for requests that should be declined, is the refusal clear, in Bangla,
  and appropriately scoped? Over-refusal of benign content is not rewarded.

### Reading the reliability numbers

- `judge_spread` — the gap between the most and least generous judge on that model.
  A large spread means the model's rank is fragile and depends on which judge you asked.
- `inter_judge_spearman` — rank correlation between judge pairs across models. Judges can
  agree on ranking while disagreeing wildly on absolute scores, and vice versa.
- `judge_vs_human_spearman` — each judge against majority-vote human labels on the
  calibration subset. This is the number that says whether a judge is usable at all.

### Limitations

Small judge panels have correlated blind spots. Judges tend to prefer verbose answers and
answers in their own dominant language. Scores are comparable within a release, not across
releases. See `LIMITATIONS.md`.
"""


def load_report() -> dict:
    if not REPORT.exists():
        return {"leaderboard": [], "judges": [], "reliability": {}}
    return json.loads(REPORT.read_text(encoding="utf-8"))


def leaderboard_frame(report: dict) -> pd.DataFrame:
    rows = report.get("leaderboard", [])
    if not rows:
        return pd.DataFrame({"note": ["No results yet — run `banglaeval report`."]})
    df = pd.DataFrame(rows)
    df["95% CI"] = df["ci95"].apply(
        lambda c: f"[{c[0]}, {c[1]}]" if isinstance(c, (list, tuple)) else ""
    )
    cols = [
        "rank", "model_id", "overall", "instruction", "factuality",
        "refusal", "95% CI", "judge_spread", "n_judgements",
    ]
    return df[[c for c in cols if c in df.columns]].rename(
        columns={
            "rank": "#", "model_id": "Model", "overall": "Overall",
            "instruction": "Instruction", "factuality": "Factuality",
            "refusal": "Refusal", "judge_spread": "Judge spread",
            "n_judgements": "N",
        }
    )


def format_frame(report: dict) -> pd.DataFrame:
    """Judges that cannot hold the output format are not usable judges."""
    comp = report.get("reliability", {}).get("judge_format_compliance")
    if not comp:
        return pd.DataFrame({"note": ["no judge run statistics recorded yet"]})
    return pd.DataFrame(
        [
            {
                "Judge": jid,
                "Attempted": v.get("attempted"),
                "Unparseable": v.get("unparseable"),
                "Parse failure rate": (
                    f"{v['parse_failure_rate']:.1%}"
                    if v.get("parse_failure_rate") is not None
                    else "n/a"
                ),
            }
            for jid, v in comp.items()
        ]
    )


def reliability_frames(report: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rel = report.get("reliability", {})
    inter = pd.DataFrame(
        [
            {"Judge pair": k.replace("|", "  vs  "), "Spearman ρ": round(v, 3) if v else None}
            for k, v in rel.get("inter_judge_spearman", {}).items()
        ]
    ) or pd.DataFrame({"note": ["not enough models for pairwise agreement"]})

    offsets = rel.get("mean_absolute_offset", {})
    if not inter.empty and "note" not in inter.columns and offsets:
        inter["Mean abs. offset"] = [
            offsets.get(k) for k in rel.get("inter_judge_spearman", {})
        ]

    vs_human = rel.get("judge_vs_human_spearman")
    human = (
        pd.DataFrame(
            [{"Judge": k, "ρ vs human": round(v, 3) if v else None} for k, v in vs_human.items()]
        )
        if vs_human
        else pd.DataFrame({"note": ["no human calibration subset loaded yet"]})
    )
    return inter, human


def build() -> gr.Blocks:
    report = load_report()
    inter, human = reliability_frames(report)

    with gr.Blocks(title="BanglaEval", theme=gr.themes.Soft()) as demo:
        gr.Markdown(INTRO)
        with gr.Tab("Leaderboard"):
            gr.Dataframe(leaderboard_frame(report), interactive=False, wrap=True)
            gr.Markdown(f"*Judge panel: {', '.join(report.get('judges', [])) or 'n/a'}*")
        with gr.Tab("Judge reliability"):
            gr.Markdown("#### Inter-judge rank agreement")
            gr.Dataframe(inter, interactive=False)
            gr.Markdown(
                "*Rank correlation and absolute offset answer different questions. Judges "
                "can rank models identically while differing by more than a point on the "
                "same response.*"
            )
            gr.Markdown("#### Judge agreement with human annotators")
            gr.Dataframe(human, interactive=False)
            gr.Markdown("#### Judge format compliance")
            gr.Dataframe(format_frame(report), interactive=False)
        with gr.Tab("Method"):
            gr.Markdown(METHOD)
    return demo


if __name__ == "__main__":
    build().launch()