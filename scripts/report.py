#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from msmarco_hybrid.eval.report import render_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate markdown report from results JSON")
    parser.add_argument("--results", default="artifacts/results.json", help="Path to results JSON")
    parser.add_argument("--output", default="artifacts/report.md", help="Output markdown report path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.results).open("r", encoding="utf-8") as handle:
        results = json.load(handle)

    report = render_report(results)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        handle.write(report)


if __name__ == "__main__":
    main()
