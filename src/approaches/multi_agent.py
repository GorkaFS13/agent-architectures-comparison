"""Approach (c): a multi-agent system orchestrated with LangGraph.

Roles:
    planner     — decomposes the task into steps for workers, or answers
                  directly when the task doesn't need the team
    workers     — one tool-loop agent per step, each seeing prior step results
    synthesizer — combines step results into the final answer (no tools)

The graph has a real conditional edge: if the planner answers directly, the
run ends there and the team is never spun up — decomposition has a cost, and
part of the study is measuring when it pays off.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..types import RunResult
from .tool_loop import run_tool_loop

PLANNER_SYSTEM = (
    "You are the planner of a small agent team. Workers can use exact tools: "
    "calculator, date_info, days_between, sha256.\n"
    "If the task genuinely needs computation or several distinct lookups, break "
    "it into 1-3 minimal steps, one per line, each in exactly this format:\n"
    "STEP: <self-contained instruction for one worker>\n"
    "If instead the task is simple enough to answer directly with full "
    "confidence, reply with a single line:\n"
    "ANSWER: <your final answer>\n"
    "The ANSWER line must contain only the value asked for — no units unless "
    "requested, no explanations. Never output both STEP and ANSWER lines."
)

WORKER_SYSTEM = (
    "You are a worker agent executing one step of a plan. Use your tools for "
    "any arithmetic, date or hashing work instead of computing mentally — tools "
    "are exact, mental math is not.\n"
    "Finish your reply with a single final line in exactly this format:\n"
    "RESULT: <what this step produced>"
)

SYNTHESIZER_SYSTEM = (
    "You are the synthesizer of an agent team. You receive the original task "
    "and the results produced by the workers. Trust the worker results — they "
    "come from exact tools. Reply with a single final line in exactly this "
    "format:\n"
    "ANSWER: <the final answer to the original task>\n"
    "The ANSWER line must contain only the value asked for — no units unless "
    "requested, no explanations."
)


class TeamState(TypedDict):
    task: str
    plan: list[str]
    step_results: list[dict]
    text: str
    input_tokens: int
    output_tokens: int
    llm_calls: int


def _usage(state: TeamState, result) -> dict:
    return {
        "input_tokens": state["input_tokens"] + result.input_tokens,
        "output_tokens": state["output_tokens"] + result.output_tokens,
        "llm_calls": state["llm_calls"] + result.llm_calls,
    }


def _build_graph(provider):
    def plan(state: TeamState) -> dict:
        response = provider.chat(
            [{"role": "user", "content": state["task"]}], system=PLANNER_SYSTEM
        )
        steps = [line.split("STEP:", 1)[1].strip()
                 for line in response.text.splitlines()
                 if line.strip().startswith("STEP:")]
        if not steps and "ANSWER:" not in response.text:
            steps = [state["task"]]  # unusable plan: one worker takes the whole task
        return {"plan": steps, "text": "" if steps else response.text,
                **_usage(state, RunResult(text="", llm_calls=1,
                                          input_tokens=response.input_tokens,
                                          output_tokens=response.output_tokens))}

    def route_after_plan(state: TeamState) -> str:
        return "work" if state["plan"] else END  # planner answered directly

    def work(state: TeamState) -> dict:
        updates = dict(_usage(state, RunResult(text="")))
        step_results = []
        for step in state["plan"]:
            prompt = _worker_prompt(state["task"], step, step_results)
            run = run_tool_loop(prompt, provider, WORKER_SYSTEM)
            step_results.append({"step": step, "result": run.text})
            updates["input_tokens"] += run.input_tokens
            updates["output_tokens"] += run.output_tokens
            updates["llm_calls"] += run.llm_calls
        updates["step_results"] = step_results
        return updates

    def synthesize(state: TeamState) -> dict:
        done = "\n".join(f"- Step: {r['step']}\n  {r['result']}"
                         for r in state["step_results"])
        prompt = f"Original task:\n{state['task']}\n\nWorker results:\n{done}"
        response = provider.chat(
            [{"role": "user", "content": prompt}], system=SYNTHESIZER_SYSTEM
        )
        return {"text": "" if response.refused else response.text,
                **_usage(state, RunResult(text="", llm_calls=1,
                                          input_tokens=response.input_tokens,
                                          output_tokens=response.output_tokens))}

    graph = StateGraph(TeamState)
    graph.add_node("plan", plan)
    graph.add_node("work", work)
    graph.add_node("synthesize", synthesize)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan, {"work": "work", END: END})
    graph.add_edge("work", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


def _worker_prompt(task: str, step: str, prior: list[dict]) -> str:
    parts = [f"Overall task:\n{task}", f"Your assigned step:\n{step}"]
    if prior:
        done = "\n".join(f"- {p['step']} -> {p['result']}" for p in prior)
        parts.append(f"Results from completed steps:\n{done}")
    return "\n\n".join(parts)


def run_task(task: dict, provider) -> RunResult:
    graph = _build_graph(provider)
    state = graph.invoke({
        "task": task["prompt"], "plan": [], "step_results": [],
        "text": "", "input_tokens": 0, "output_tokens": 0, "llm_calls": 0,
    })
    return RunResult(text=state["text"], input_tokens=state["input_tokens"],
                     output_tokens=state["output_tokens"], llm_calls=state["llm_calls"])
