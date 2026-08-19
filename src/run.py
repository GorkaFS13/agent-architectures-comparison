"""Run one approach over the task battery and write a results JSON.

Usage:
    python -m src.run --approach prompting --provider mock
    python -m src.run --approach single-agent --provider anthropic --model claude-opus-5
    python -m src.run --approach single-agent --provider ollama --model llama3.1
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from .approaches import APPROACHES
from .evaluate import extract_answer, score
from .providers import get_provider
from .types import RunResult


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach", choices=sorted(APPROACHES), default="prompting")
    parser.add_argument("--provider", choices=["mock", "anthropic", "ollama"], required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--tasks", default="tasks/tasks.json")
    parser.add_argument("--out", default=None, help="defaults to results/<approach>-<provider>.json")
    args = parser.parse_args()

    provider = get_provider(args.provider, args.model)
    run_approach = APPROACHES[args.approach]
    tasks = json.loads(Path(args.tasks).read_text())

    records = []
    for task in tasks:
        start = time.perf_counter()
        try:
            result = run_approach(task, provider)
            error = None
        except Exception as exc:  # a crashed task counts as failed, not as a crashed run
            result, error = RunResult(text=""), f"{type(exc).__name__}: {exc}"
        latency = time.perf_counter() - start

        answer = extract_answer(result.text)
        passed = error is None and score(task, answer)
        records.append({
            "id": task["id"], "category": task["category"],
            "passed": passed, "answer": answer,
            "latency_s": round(latency, 2), "llm_calls": result.llm_calls,
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "error": error,
        })
        print(f"[{'PASS' if passed else 'FAIL'}] {task['id']} "
              f"({latency:.1f}s, {result.llm_calls} calls, "
              f"{result.input_tokens + result.output_tokens} tok)"
              + (f" — {error}" if error else ""))

    summary = summarize(records)
    out_path = Path(args.out or f"results/{args.approach}-{args.provider}.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({
        "approach": args.approach, "provider": provider.name,
        "summary": summary, "tasks": records,
    }, indent=2))

    print(f"\n{args.approach} on {provider.name}: "
          f"{summary['passed']}/{summary['total']} ({summary['accuracy']:.0%}) | "
          f"{summary['total_tokens']} tokens | {summary['mean_latency_s']}s mean latency")
    for category, stats in summary["by_category"].items():
        print(f"  {category}: {stats['passed']}/{stats['total']}")
    print(f"Results written to {out_path}")


def summarize(records: list[dict]) -> dict:
    by_category: dict[str, dict] = defaultdict(lambda: {"passed": 0, "total": 0})
    for record in records:
        stats = by_category[record["category"]]
        stats["total"] += 1
        stats["passed"] += record["passed"]
    total, passed = len(records), sum(r["passed"] for r in records)
    return {
        "total": total, "passed": passed,
        "accuracy": passed / total if total else 0.0,
        "mean_latency_s": round(sum(r["latency_s"] for r in records) / total, 2) if total else 0,
        "total_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in records),
        "total_llm_calls": sum(r["llm_calls"] for r in records),
        "by_category": dict(by_category),
    }


if __name__ == "__main__":
    main()
