from . import prompting, single_agent

APPROACHES = {
    "prompting": prompting.run_task,
    "single-agent": single_agent.run_task,
    # "multi-agent": added in phase 4 (LangGraph planner + workers)
}
