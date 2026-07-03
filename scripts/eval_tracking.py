#!/usr/bin/env python3
"""Evaluate tracking CSV metrics."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.metrics import evaluate_tracking_csv, format_metrics_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate tracking CSV output.")
    parser.add_argument("csv", help="Path to tracking CSV file.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print metrics as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    csv_path = Path(args.csv)
    metrics = evaluate_tracking_csv(csv_path)

    if args.json:
        print(json.dumps(metrics.as_dict(), indent=2))
    else:
        print(format_metrics_report(metrics, csv_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
