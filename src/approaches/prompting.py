"""Approach (a): direct prompting — a single LLM call, no tools, no loop.

This is the baseline every other approach is measured against.
"""

from __future__ import annotations

SYSTEM = (
    "You are solving a task. Reason as needed, then finish your reply with a "
    "single final line in exactly this format:\n"
    "ANSWER: <your final answer>\n"
    "The ANSWER line must contain only the value asked for — no units unless "
    "requested, no explanations."
)


def run_task(task: dict, provider) -> str:
    return provider.complete(task["prompt"], system=SYSTEM).text
