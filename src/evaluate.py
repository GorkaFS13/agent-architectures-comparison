"""Scoring: compare a model's final answer against a task's expected value."""

from __future__ import annotations

import re

ANSWER_PATTERN = re.compile(r"ANSWER:\s*(.+?)\s*$", re.MULTILINE)
NUMERIC_TOLERANCE = 1e-6


def extract_answer(text: str) -> str | None:
    """All approaches are instructed to end with a line 'ANSWER: <value>'."""
    matches = ANSWER_PATTERN.findall(text)
    return matches[-1] if matches else None


def _parse_number(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace("€", "").replace("EUR", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    return float(match.group()) if match else None


def score(task: dict, answer: str | None) -> bool:
    if answer is None:
        return False
    expected = task["expected"]
    kind, value = expected["type"], expected["value"]
    if kind == "exact":
        return answer.strip().lower() == str(value).strip().lower()
    if kind == "contains":
        return str(value).strip().lower() in answer.strip().lower()
    if kind == "numeric":
        parsed = _parse_number(answer)
        return parsed is not None and abs(parsed - float(value)) <= NUMERIC_TOLERANCE
    raise ValueError(f"Unknown expected type: {kind}")
