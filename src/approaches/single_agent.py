"""Approach (b): a single agent — one LLM in a tool-use loop."""

from __future__ import annotations

from ..types import RunResult
from .tool_loop import MAX_TURNS, run_tool_loop  # noqa: F401  (MAX_TURNS re-exported for tests)

SYSTEM = (
    "You are an agent solving a task. You have tools available: use them for "
    "any arithmetic, date or hashing work instead of computing mentally — tools "
    "are exact, mental math is not. You may call several tools, and call a tool "
    "again if a result looks wrong.\n"
    "When you are confident, finish your reply with a single final line in "
    "exactly this format:\n"
    "ANSWER: <your final answer>\n"
    "The ANSWER line must contain only the value asked for — no units unless "
    "requested, no explanations."
)


def run_task(task: dict, provider) -> RunResult:
    return run_tool_loop(task["prompt"], provider, SYSTEM)
