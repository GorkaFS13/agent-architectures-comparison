from . import multi_agent, prompting, single_agent

APPROACHES = {
    "prompting": prompting.run_task,
    "single-agent": single_agent.run_task,
    "multi-agent": multi_agent.run_task,
}
