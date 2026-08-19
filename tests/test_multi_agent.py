from src.approaches import multi_agent
from src.types import ChatResponse, ToolCall


class ScriptedProvider:
    name = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, system=None):
        self.calls.append({"system": system, "tools": tools is not None})
        return self.responses.pop(0)


TASK = {"id": "t", "category": "tool_use", "prompt": "What is 2+2?"}


def test_full_pipeline_plan_work_synthesize():
    provider = ScriptedProvider([
        # planner: one step
        ChatResponse(text="STEP: compute 2+2 with the calculator",
                     input_tokens=10, output_tokens=5),
        # worker: tool call, then result
        ChatResponse(text="", tool_calls=[ToolCall(id="c1", name="calculator",
                                                   arguments={"expression": "2+2"})],
                     input_tokens=20, output_tokens=4),
        ChatResponse(text="RESULT: 4", input_tokens=25, output_tokens=3),
        # synthesizer
        ChatResponse(text="ANSWER: 4", input_tokens=30, output_tokens=3),
    ])
    result = multi_agent.run_task(TASK, provider)

    assert result.text == "ANSWER: 4"
    assert result.llm_calls == 4
    assert (result.input_tokens, result.output_tokens) == (85, 15)
    # planner and synthesizer run without tools; the worker runs with them
    assert [c["tools"] for c in provider.calls] == [False, True, True, False]


def test_planner_direct_answer_skips_the_team():
    provider = ScriptedProvider([ChatResponse(text="ANSWER: 42",
                                              input_tokens=8, output_tokens=2)])
    result = multi_agent.run_task(TASK, provider)
    assert result.text == "ANSWER: 42"
    assert result.llm_calls == 1
    assert not provider.responses  # nothing else was called


def test_unusable_plan_falls_back_to_single_worker_step():
    provider = ScriptedProvider([
        ChatResponse(text="I will help with that."),  # neither STEP: nor ANSWER:
        ChatResponse(text="RESULT: 4"),               # worker gets the whole task
        ChatResponse(text="ANSWER: 4"),               # synthesizer
    ])
    result = multi_agent.run_task(TASK, provider)
    assert result.text == "ANSWER: 4"
    assert result.llm_calls == 3


def test_second_worker_sees_first_workers_result():
    provider = ScriptedProvider([
        ChatResponse(text="STEP: first thing\nSTEP: second thing"),
        ChatResponse(text="RESULT: alpha"),
        ChatResponse(text="RESULT: beta"),
        ChatResponse(text="ANSWER: alpha+beta"),
    ])
    result = multi_agent.run_task(TASK, provider)
    assert result.text == "ANSWER: alpha+beta"
    assert result.llm_calls == 4


def test_worker_prompt_includes_prior_results():
    prompt = multi_agent._worker_prompt(
        "the task", "step two", [{"step": "step one", "result": "RESULT: alpha"}]
    )
    assert "step two" in prompt
    assert "RESULT: alpha" in prompt
