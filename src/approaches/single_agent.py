"""Approach (b): a single agent — one LLM in a tool-use loop.

The model decides when to call tools (calculator, dates, hashing); the loop
executes them and feeds results back until the model answers or the turn
budget runs out.
"""

from __future__ import annotations

from ..tools import TOOLS, execute_tool
from ..types import RunResult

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

MAX_TURNS = 8


def run_task(task: dict, provider) -> RunResult:
    messages = [{"role": "user", "content": task["prompt"]}]
    result = RunResult(text="")

    for _ in range(MAX_TURNS):
        response = provider.chat(messages, tools=TOOLS, system=SYSTEM)
        result.llm_calls += 1
        result.input_tokens += response.input_tokens
        result.output_tokens += response.output_tokens

        if response.refused:
            return result
        result.text = response.text
        if not response.tool_calls:
            return result

        messages.append({"role": "assistant", "content": response.text,
                         "tool_calls": response.tool_calls})
        for call in response.tool_calls:
            messages.append({
                "role": "tool", "tool_call_id": call.id, "name": call.name,
                "content": execute_tool(call.name, call.arguments),
            })

    return result  # turn budget exhausted: last text stands, likely no ANSWER line
