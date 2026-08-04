# Limitations

Stating these plainly is part of the contribution. A leaderboard that hides its
failure modes is worse than no leaderboard.

## Judge limitations
- **Correlated blind spots.** Three judges are not three independent observers. Models
  trained on overlapping data share biases, so agreement between them overstates
  reliability.
- **Family favouritism.** A judge may score a candidate from its own model family more
  generously. Where the panel and the candidate set overlap, this is flagged in results.
- **Verbosity bias.** Judges reward longer answers. Response-length statistics are
  reported alongside scores so readers can discount for this.
- **Language asymmetry.** Judges are stronger in English than Bangla. Reliability
  measured here is an upper bound on reliability for lower-resource languages still.
- **Position and formatting effects.** Scores are pointwise rather than pairwise, which
  avoids position bias but is more sensitive to rubric wording.

## Benchmark limitations
- **Size.** v0 is a smoke-test set. Rankings are not meaningful below ~300 items per track.
- **Coverage.** Items skew toward Bangladeshi rather than West Bengal Bangla, and toward
  written standard rather than regional varieties.
- **Reference staleness.** Factuality references are correct as of the release date and
  are not continuously revalidated.
- **Contamination.** Public benchmark items may enter future training data. Each release
  holds back a private split to detect this.

## Statistical limitations
- Bootstrap confidence intervals assume items are exchangeable, which is imperfect across
  heterogeneous tracks.
- The human calibration subset is small; `judge_vs_human_spearman` is directional and
  should not be quoted as a precise coefficient.
- Spearman on a handful of models is a noisy estimate. Rank correlations over fewer than
  ~8 models should be read as indicative only.

## Scope
Scores are comparable within a release, not across releases. Rubrics, judge versions and
item sets all change between releases; every result file records the exact configuration
that produced it.
