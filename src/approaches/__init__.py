from . import prompting

APPROACHES = {
    "prompting": prompting.run_task,
    # "single-agent": added in phase 3 (one agent + tools)
    # "multi-agent": added in phase 4 (LangGraph planner + workers)
}
