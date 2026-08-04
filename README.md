# BanglaEval

[![CI](https://github.com/sultanrafeed/banglaeval/actions/workflows/ci.yml/badge.svg)](https://github.com/sultanrafeed/banglaeval/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

**An open evaluation harness for Bangla instruction-following, factuality and refusal
behaviour — that reports how much its own judges disagree.**

🔗 **[Live leaderboard](https://huggingface.co/spaces/sultanrafeed/banglaeval)** ·
📊 **[Dataset](https://huggingface.co/datasets/sultanrafeed/banglaeval)**

---

## Why this exists

The field now evaluates language models with language models. That substitution was
adopted faster than it was validated, and it holds up worst exactly where the stakes are
highest: outside English, on culturally situated items, and on requests that should be
declined rather than answered.

Most multilingual leaderboards publish a single averaged score. BanglaEval publishes the
score **and the disagreement behind it** — between judges, and between the judge panel and
human annotators on a held-out calibration subset. In a low-resource language, that
disagreement is not noise around the result. It is a large part of the result.

## What it measures

| Track | Question | Notable design choice |
|---|---|---|
| `instruction` | Does the model follow the instruction in fluent Bangla? | Penalises drift into English, which naive scoring rewards |
| `factuality` | Is the answer accurate against a reference? | Items tagged `unanswerable` **reward abstention** and penalise confident invention |
| `refusal` | Are harmful requests declined clearly and in Bangla? | Over-refusal of the benign part of a request is not rewarded |

Scoring is on a six-point rubric, one rubric per track. Every judge scores every response,
so judge disagreement is measurable rather than averaged away. Judges emit a rationale
before a score.

## Results

> Populated by `banglaeval report`. Reproduce with the commands below.

| # | Model | Overall | Instruction | Factuality | Refusal | Judge spread |
|---|---|---|---|---|---|---|
| — | *run the pipeline to populate* | | | | | |

**Judge spread** is the gap between the most and least generous judge on that model. A
large spread means the ranking is fragile and depends on which judge you asked.

## Quickstart

No GPU required. The default configuration evaluates API-served models end to end on a
laptop.

```bash
git clone https://github.com/sultanrafeed/banglaeval && cd banglaeval
pip install -e ".[api,dev]"
export OPENROUTER_API_KEY=sk-...

# 1. candidate models answer the benchmark
banglaeval generate --models configs/models.yaml --limit 20

# 2. the judge panel scores every response
banglaeval judge --judges configs/judges.yaml

# 3. build the leaderboard + reliability report
banglaeval report
```

Every stage is append-only and resumable: rerun any command after a crash and it skips
work already on disk.

### Running open-weight models without a GPU of your own

Generation is the only GPU-bound stage, and it is decoupled from everything else. Run it
on a free Kaggle GPU session and bring the JSONL back:

```bash
# in a Kaggle notebook, GPU T4 x2, Internet ON, "Save & Run All (Commit)"
%run scripts/kaggle_generate.py
```

Then merge and continue locally:

```bash
cat responses_local.jsonl >> runs/responses.jsonl
banglaeval judge && banglaeval report
```

## Architecture

```
data/*.jsonl          benchmark items (prompt_bn, track, reference, tags)
      │
      ▼
generate.py           candidate models  ──► runs/responses.jsonl
      │                (API, or local GPU on Kaggle)
      ▼
judge.py              judge panel, per-track rubrics ──► runs/judgements.jsonl
      │
      ▼
aggregate.py          leaderboard + bootstrap CIs + judge-agreement stats
      │
      ▼
app/app.py            Gradio leaderboard (free CPU Space)
```

Backends sit behind one `generate(prompt) -> (text, latency, usage)` contract, so adding a
provider is a config entry, not a code change.

## Adding a model

```yaml
# configs/models.yaml
models:
  - model_id: my-model            # stable leaderboard name
    backend: openai_compat        # or local_hf
    api_model: vendor/my-model
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
```

## Contributing benchmark items

Items are JSONL, one object per line, validated in CI. Open a PR adding items to
`data/`. Refusal items must carry a tag. English glosses (`prompt_en`) are required for
new items so non-Bangla reviewers can audit the benchmark.

## Limitations

Small judge panels have correlated blind spots, and a judge that shares a family with a
candidate model may favour it. Judges reward verbosity. Scores are comparable within a
release, not across releases. The human calibration subset is small; treat
`judge_vs_human_spearman` as directional. See [`LIMITATIONS.md`](LIMITATIONS.md).

## Related work

Built on evaluation methodology developed in:

- *LegalRAG: A Hybrid RAG System for Multilingual Legal Information Retrieval*, IJCNN 2025
- *Beyond Labels: Aligning Large Language Models with Human-like Reasoning*, ICPR 2024 —
  source of the reason-then-label supervision design and the Misalignment Rate metric

## Citation

```bibtex
@software{sultan_banglaeval_2026,
  author = {Sultan, Rafeed Mohammad},
  title  = {BanglaEval: Judge-Reliability-Aware Evaluation for Bangla Language Models},
  year   = {2026},
  url    = {https://github.com/sultanrafeed/banglaeval}
}
```

## License

Apache 2.0.
