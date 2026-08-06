"""Command line interface.

    banglaeval generate --models configs/models.yaml
    banglaeval judge    --judges configs/judges.yaml
    banglaeval report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_ITEMS = "data/all.jsonl"
DEFAULT_RESPONSES = "runs/responses.jsonl"
DEFAULT_JUDGEMENTS = "runs/judgements.jsonl"
DEFAULT_HUMAN = "data/human_calibration.jsonl"
DEFAULT_JUDGE_STATS = "runs/judge_stats.json"
DEFAULT_REPORT = "app/leaderboard.json"


def _load_yaml(path: str) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="banglaeval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="run candidate models over the benchmark")
    g.add_argument("--models", default="configs/models.yaml")
    g.add_argument("--items", default=DEFAULT_ITEMS)
    g.add_argument("--out", default=DEFAULT_RESPONSES)
    g.add_argument("--only", help="run a single model_id from the config")
    g.add_argument("--limit", type=int, help="first N items only (smoke test)")

    j = sub.add_parser("judge", help="score responses with the judge panel")
    j.add_argument("--judges", default="configs/judges.yaml")
    j.add_argument("--items", default=DEFAULT_ITEMS)
    j.add_argument("--responses", default=DEFAULT_RESPONSES)
    j.add_argument("--out", default=DEFAULT_JUDGEMENTS)
    j.add_argument("--only")

    r = sub.add_parser("report", help="build leaderboard.json")
    r.add_argument("--items", default=DEFAULT_ITEMS)
    r.add_argument("--judgements", default=DEFAULT_JUDGEMENTS)
    r.add_argument("--human", default=DEFAULT_HUMAN)
    r.add_argument("--judge-stats", default=DEFAULT_JUDGE_STATS)
    r.add_argument("--out", default=DEFAULT_REPORT)

    args = parser.parse_args(argv)

    if args.cmd == "generate":
        from .generate import run_generation

        for spec in _load_yaml(args.models)["models"]:
            if args.only and spec["model_id"] != args.only:
                continue
            print(f"==> generating: {spec['model_id']}")
            run_generation(args.items, spec, args.out, limit=args.limit)

    elif args.cmd == "judge":
        from .judge import run_judging

        for spec in _load_yaml(args.judges)["judges"]:
            if args.only and spec["model_id"] != args.only:
                continue
            print(f"==> judging with: {spec['model_id']}")
            run_judging(args.items, args.responses, spec, args.out)

    elif args.cmd == "report":
        from .aggregate import aggregate, write_report

        human = args.human if Path(args.human).exists() else None
        stats = args.judge_stats if Path(args.judge_stats).exists() else None
        report = aggregate(args.items, args.judgements, human, stats)
        write_report(report, args.out)
        print(json.dumps(report["leaderboard"], indent=2, ensure_ascii=False))
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())