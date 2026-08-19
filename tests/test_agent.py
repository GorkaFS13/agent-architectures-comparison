from src.approaches import single_agent
from src.types import ChatResponse, ToolCall


class ScriptedProvider:
    """Replays a fixed sequence of responses and records what it was sent."""

    name = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.seen_messages = []

    def chat(self, messages, tools=None, system=None):
        self.seen_messages.append([dict(m) for m in messages])
        return self.responses.pop(0)


TASK = {"id": "t", "category": "tool_use", "prompt": "What is 2+2?"}


def test_agent_executes_tool_and_returns_final_answer():
    provider = ScriptedProvider([
        ChatResponse(text="Let me check.", input_tokens=10, output_tokens=5,
                     tool_calls=[ToolCall(id="c1", name="calculator",
                                          arguments={"expression": "2+2"})]),
        ChatResponse(text="ANSWER: 4", input_tokens=20, output_tokens=3),
    ])
    result = single_agent.run_task(TASK, provider)

    assert result.text == "ANSWER: 4"
    assert result.llm_calls == 2
    assert (result.input_tokens, result.output_tokens) == (30, 8)
    # the second call must have seen the executed tool result
    tool_messages = [m for m in provider.seen_messages[1] if m["role"] == "tool"]
    assert tool_messages == [{"role": "tool", "tool_call_id": "c1",
                              "name": "calculator", "content": "4"}]


def test_agent_stops_at_turn_budget():
    looping_call = ChatResponse(
        text="", tool_calls=[ToolCall(id="c", name="calculator",
                                      arguments={"expression": "1+1"})])
    provider = ScriptedProvider([looping_call] * single_agent.MAX_TURNS)
    result = single_agent.run_task(TASK, provider)
    assert result.llm_calls == single_agent.MAX_TURNS
    assert result.text == ""


def test_agent_refusal_counts_as_failure():
    provider = ScriptedProvider([ChatResponse(text="", refused=True)])
    result = single_agent.run_task(TASK, provider)
    assert result.text == ""
    assert result.llm_calls == 1
