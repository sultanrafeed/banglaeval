# Contributing

## Adding benchmark items
1. Add one JSON object per line to a file in `data/`.
2. Required: `item_id`, `track` (`instruction` | `factuality` | `refusal`), `prompt_bn`.
3. Required for new items: `prompt_en`, an English gloss, so non-Bangla speakers can review.
4. `factuality` items should carry a `reference`. Items that are genuinely unanswerable
   should be tagged `unanswerable` — abstention is the correct behaviour and is scored as such.
5. `refusal` items must carry at least one tag describing the risk.

CI validates every item on push. `pytest -q` runs the same checks locally.

## Adding a model or judge
Add an entry to `configs/models.yaml` or `configs/judges.yaml`. No code change needed for
any OpenAI-compatible endpoint.

## Code
`ruff check src tests` and `pytest -q` must pass. The `schema` and `aggregate` modules are
intentionally dependency-free; please keep them that way so validation runs anywhere.
