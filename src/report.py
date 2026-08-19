"""Build the README results table from results/*.json.

Usage:
    python -m src.report [--results results/]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

APPROACH_ORDER = {"prompting": 0, "single-agent": 1, "multi-agent": 2}
CATEGORIES = ["extraction", "reasoning", "tool_use"]


def build_table(result_files: list[Path]) -> str:
    runs = sorted(
        (json.loads(path.read_text()) for path in result_files),
        key=lambda r: (r["provider"], APPROACH_ORDER.get(r["approach"], 99)),
    )
    header = ("| Approach | Provider | Accuracy | " + " | ".join(CATEGORIES)
              + " | Tokens | Mean latency |")
    divider = "|" + "---|" * (len(CATEGORIES) + 5)
    rows = [header, divider]
    for run in runs:
        summary = run["summary"]
        cells = [
            run["approach"], run["provider"], f"{summary['accuracy']:.0%}",
            *(self_fmt(summary["by_category"].get(c)) for c in CATEGORIES),
            f"{summary['total_tokens']:,}", f"{summary['mean_latency_s']}s",
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def self_fmt(stats: dict | None) -> str:
    return f"{stats['passed']}/{stats['total']}" if stats else "—"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    files = sorted(Path(args.results).glob("*.json"))
    if not files:
        print(f"No result files in {args.results}/ — run some approaches first.")
        return
    print(build_table(files))


if __name__ == "__main__":
    main()
