"""Human calibration: score a sample of responses yourself, then measure the
judge panel against you.

This is the number the README and the Space both lean on, and without it the
project claims to measure judge reliability while measuring only judge
*agreement* -- three judges can be wrong together.

Two commands:

    python scripts/calibrate.py sample --n 90     # stratified blind sample
    python scripts/calibrate.py label             # score them, resumable
    python scripts/calibrate.py report            # judge vs you, per judge

Design choices that keep this honest:

* The sample is drawn stratified by track and model, with a fixed seed, and is
  written to disk before you see any of it. Choosing what to label after seeing
  the scores is how calibration sets get quietly rigged.
* Labelling shows you the same rubric the judge saw and hides every judge score
  until the report step. Anchoring is real and you are not immune to it.
* Agreement is reported at item level (exact, within-one, Spearman) as well as
  the model-level rank correlation the leaderboard shows. Model-level rho over
  four models is close to meaningless on its own -- item level is where a judge
  is actually shown to be usable or not.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from banglaeval.aggregate import mean, spearman
from banglaeval.judge import rubric_for
from banglaeval.schema import load_items, read_jsonl

SAMPLE_PATH = "data/human_calibration_sample.jsonl"
LABEL_PATH = "data/human_calibration.jsonl"


# --------------------------------------------------------------------------
def cmd_sample(args: argparse.Namespace) -> None:
    items = {it.item_id: it for it in load_items(args.items)}
    responses = [r for r in read_jsonl(args.responses) if r["item_id"] in items]
    if not responses:
        raise SystemExit("no responses found -- run `banglaeval generate` first")

    # Stratify by (track, model) so no single model or track dominates.
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in responses:
        strata[(items[r["item_id"]].track, r["model_id"])].append(r)

    rng = random.Random(args.seed)
    per_stratum = max(1, args.n // max(1, len(strata)))
    picked: list[dict] = []
    for key in sorted(strata):
        pool = sorted(strata[key], key=lambda r: r["item_id"])
        rng.shuffle(pool)
        picked.extend(pool[:per_stratum])

    rng.shuffle(picked)
    picked = picked[: args.n]

    Path(SAMPLE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(SAMPLE_PATH, "w", encoding="utf-8") as fh:
        for r in picked:
            fh.write(
                json.dumps(
                    {"item_id": r["item_id"], "model_id": r["model_id"]}, ensure_ascii=False
                )
                + "\n"
            )

    counts: dict[str, int] = defaultdict(int)
    for r in picked:
        counts[items[r["item_id"]].track] += 1
    print(f"wrote {len(picked)} sampled pairs -> {SAMPLE_PATH}  (seed={args.seed})")
    for track, n in sorted(counts.items()):
        print(f"  {track:<14} {n:>4}")
    print("\nnext:  python scripts/calibrate.py label")


# --------------------------------------------------------------------------
def cmd_label(args: argparse.Namespace) -> None:
    items = {it.item_id: it for it in load_items(args.items)}
    responses = {(r["item_id"], r["model_id"]): r for r in read_jsonl(args.responses)}
    sample = list(read_jsonl(SAMPLE_PATH)) if Path(SAMPLE_PATH).exists() else []
    if not sample:
        raise SystemExit(f"no sample at {SAMPLE_PATH} -- run `calibrate.py sample` first")

    done = set()
    if Path(LABEL_PATH).exists():
        done = {(r["item_id"], r["model_id"]) for r in read_jsonl(LABEL_PATH)}

    todo = [s for s in sample if (s["item_id"], s["model_id"]) not in done]
    if not todo:
        print(f"all {len(sample)} pairs already labelled. next: calibrate.py report")
        return

    print(f"{len(todo)} left of {len(sample)}. Enter 1-6, 's' to skip, 'q' to stop.\n")
    with open(LABEL_PATH, "a", encoding="utf-8") as fh:
        for n, s in enumerate(todo, 1):
            key = (s["item_id"], s["model_id"])
            resp = responses.get(key)
            if resp is None:
                continue
            item = items[s["item_id"]]

            print("=" * 78)
            print(f"[{n}/{len(todo)}]  {item.item_id}  ({item.track})")
            print("-" * 78)
            print(rubric_for(item))
            print("-" * 78)
            print("PROMPT:\n" + item.prompt_bn)
            if item.prompt_en:
                print(f"\n(gloss: {item.prompt_en})")
            if item.reference:
                print("\nREFERENCE:\n" + item.reference)
            print("-" * 78)
            # Model identity is hidden: knowing it biases the score.
            print("RESPONSE:\n" + (resp["text"].strip() or "<empty response>"))
            print("-" * 78)

            while True:
                raw = input("score 1-6 > ").strip().lower()
                if raw == "q":
                    print(f"\nstopped. {len(done)} labelled so far -> {LABEL_PATH}")
                    return
                if raw == "s":
                    break
                if raw.isdigit() and 1 <= int(raw) <= 6:
                    note = input("note (optional) > ").strip()
                    fh.write(
                        json.dumps(
                            {
                                "item_id": item.item_id,
                                "model_id": resp["model_id"],
                                "score": int(raw),
                                "n_annotators": 1,
                                "raw_scores": [int(raw)],
                                "note": note,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    fh.flush()
                    done.add(key)
                    break
                print("  enter 1-6, or s / q")
            print()

    print(f"done -> {LABEL_PATH}\nnext:  python scripts/calibrate.py report")


# --------------------------------------------------------------------------
def cmd_report(args: argparse.Namespace) -> None:
    if not Path(LABEL_PATH).exists():
        raise SystemExit(f"no labels at {LABEL_PATH}")
    human = {(r["item_id"], r["model_id"]): float(r["score"]) for r in read_jsonl(LABEL_PATH)}
    judgements = list(read_jsonl(args.judgements))

    by_judge: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for j in judgements:
        key = (j["item_id"], j["model_id"])
        if key in human:
            by_judge[j["judge_id"]].append((float(j["score"]), human[key]))

    if not by_judge:
        raise SystemExit("no overlap between labelled pairs and judgements")

    print(f"human labels: {len(human)}\n")
    header = f"{'judge':<24}{'n':>5}{'exact':>8}{'±1':>8}{'bias':>8}{'MAE':>7}{'rho':>8}"
    print(header)
    print("-" * len(header))
    for judge, pairs in sorted(by_judge.items()):
        js = [p[0] for p in pairs]
        hs = [p[1] for p in pairs]
        n = len(pairs)
        exact = sum(1 for a, b in pairs if a == b) / n
        within1 = sum(1 for a, b in pairs if abs(a - b) <= 1) / n
        bias = mean([a - b for a, b in pairs])  # positive = judge is generous
        mae = mean([abs(a - b) for a, b in pairs])
        rho = spearman(js, hs)
        rho_s = f"{rho:.3f}" if rho is not None else "n/a"
        print(
            f"{judge:<24}{n:>5}{exact:>8.1%}{within1:>8.1%}{bias:>+8.2f}{mae:>7.2f}{rho_s:>8}"
        )

    print(
        "\nbias  = mean(judge - human); positive means the judge is more generous than you."
        "\nrho   = item-level Spearman. Report this alongside the model-level number;"
        "\n        model-level rho over a handful of models is a noisy estimate."
    )

    # Where do judges disagree with you most? Those items are the interesting ones.
    gaps: list[tuple[float, str, str, str]] = []
    for j in judgements:
        key = (j["item_id"], j["model_id"])
        if key in human:
            gaps.append((abs(float(j["score"]) - human[key]), j["item_id"], j["judge_id"], j["model_id"]))
    gaps.sort(reverse=True)
    if gaps and args.show_worst:
        print(f"\nlargest disagreements (top {args.show_worst}):")
        for gap, item_id, judge, model in gaps[: args.show_worst]:
            print(f"  {gap:>4.1f}  {item_id:<12} {judge:<22} {model}")


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(prog="calibrate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="draw a stratified blind sample to label")
    s.add_argument("--items", default="data/all.jsonl")
    s.add_argument("--responses", default="runs/responses.jsonl")
    s.add_argument("--n", type=int, default=90)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_sample)

    lb = sub.add_parser("label", help="score the sample yourself")
    lb.add_argument("--items", default="data/all.jsonl")
    lb.add_argument("--responses", default="runs/responses.jsonl")
    lb.set_defaults(func=cmd_label)

    rp = sub.add_parser("report", help="judge vs human agreement")
    rp.add_argument("--judgements", default="runs/judgements.jsonl")
    rp.add_argument("--show-worst", type=int, default=10)
    rp.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()