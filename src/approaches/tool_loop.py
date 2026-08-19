"""The core tool-use loop, shared by the single agent and multi-agent workers.

The model decides when to call tools; the loop executes them and feeds results
back until the model answers or the turn budget runs out.
"""

from __future__ import annotations

from ..tools import TOOLS, execute_tool
from ..types import RunResult

MAX_TURNS = 8


def run_tool_loop(prompt: str, provider, system: str,
                  max_turns: int = MAX_TURNS) -> RunResult:
    messages = [{"role": "user", "content": prompt}]
    result = RunResult(text="")

    for _ in range(max_turns):
        response = provider.chat(messages, tools=TOOLS, system=system)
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

    result.text = ""  # turn budget exhausted without a final answer
    return result
