"""Approach (a): direct prompting — a single LLM call, no tools, no loop.

This is the baseline every other approach is measured against.
"""

from __future__ import annotations

from ..types import RunResult

SYSTEM = (
    "You are solving a task. Reason as needed, then finish your reply with a "
    "single final line in exactly this format:\n"
    "ANSWER: <your final answer>\n"
    "The ANSWER line must contain only the value asked for — no units unless "
    "requested, no explanations."
)


def run_task(task: dict, provider) -> RunResult:
    response = provider.chat(
        [{"role": "user", "content": task["prompt"]}], system=SYSTEM
    )
    return RunResult(
        text="" if response.refused else response.text,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        llm_calls=1,
    )
