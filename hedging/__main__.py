"""Command-line entry points for the two controlled markets."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hedging", description=__doc__)
    commands = parser.add_subparsers(dest="command")
    evaluate = commands.add_parser(
        "paired-evaluate", help="Compare J, H, HOLD and Delta on matched option paths"
    )
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument(
        "--checkpoint", type=Path, help="Paired J/H weights, default: published seed 11"
    )
    audit = commands.add_parser("paired-audit", help="Reconstruct holdings, costs and terminal returns")
    audit.add_argument("output", type=Path, help="Directory written by paired-evaluate")
    train = commands.add_parser("paired-train", help="Fit the two reduced PPO policies")
    train.add_argument("output", type=Path)
    train.add_argument("--seed", type=int, default=11)
    protection = commands.add_parser(
        "protection-experiment", help="Train and compare five H learners in the protection market"
    )
    protection.add_argument("output", type=Path)
    compare = commands.add_parser("score", help="Compare saved terminal returns by request ID")
    compare.add_argument("csv", type=Path)
    args = parser.parse_args(argv)
    if args.command == "paired-evaluate":
        from .benchmarks.paired.evaluation import evaluate

        evaluate(args.output, args.checkpoint)
    elif args.command == "paired-audit":
        from .benchmarks.paired.audit import audit

        audit(args.output)
    elif args.command == "paired-train":
        from .benchmarks.paired.training import train

        train(args.output, args.seed)
    elif args.command == "protection-experiment":
        from .benchmarks.protection import run

        run(args.output)
    elif args.command == "score":
        from .evaluation import compare_csv

        print(json.dumps(compare_csv(args.csv), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
