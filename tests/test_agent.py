"""Tests both agent engines (our loop and LangGraph) with a fake Gemini client: no cost.

Every test that takes `make_agent` runs twice, once per engine, so both must behave the same.
"""

from types import SimpleNamespace

import pytest
from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver

from finsight.agent.agent import GeminiAgent
from finsight.agent.graph import GraphAgent, to_message
from finsight.agent.tools import Tool


def reply(text=None, calls=None):
    """A fake response with the attributes the agent reads."""
    parts = [types.Part(function_call=c) for c in calls or []]
    if text is not None:
        parts.append(types.Part(text=text))
    return SimpleNamespace(
        text=text,
        function_calls=calls,
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=parts))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=100, candidates_token_count=10, thoughts_token_count=None
        ),
    )


def call(name, **args):
    return types.FunctionCall(name=name, args=args, id=f"id-{name}")


class FakeClient:
    """Plays back scripted replies and records what the agent sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.sent.append(list(contents))
        return self.replies.pop(0)


def echo_tool():
    return Tool("echo", "returns its input", {"type": "object"}, lambda **kw: {"got": kw})


@pytest.fixture(params=[GeminiAgent, GraphAgent], ids=["loop", "graph"])
def make_agent(request):
    def make(client, **kwargs):
        return request.param(client, "fake-model", [echo_tool()], "system", **kwargs)

    return make


def test_direct_answer_needs_no_tools(make_agent):
    result = make_agent(FakeClient([reply("Hello")])).run("Hi")
    assert result.answer == "Hello"
    assert result.tool_calls == []
    assert result.steps == 1


def test_tool_call_then_answer(make_agent):
    client = FakeClient([reply(calls=[call("echo", x=1)]), reply("Done")])
    result = make_agent(client).run("Q")
    assert result.answer == "Done"
    assert result.tool_calls[0].result == {"got": {"x": 1}}
    assert (result.steps, result.input_tokens, result.output_tokens) == (2, 200, 20)
    # Second request = question, the model's tool call turn, and our tool result.
    assert [m.role for m in client.sent[1]] == ["user", "model", "user"]
    assert client.sent[1][0].parts[0].text == "Q"
    last = client.sent[1][-1].parts[0].function_response
    assert (last.name, last.response, last.id) == ("echo", {"got": {"x": 1}}, "id-echo")


def test_tool_errors_go_back_to_the_model(make_agent):
    client = FakeClient([reply(calls=[call("missing")]), reply("Sorry")])
    result = make_agent(client).run("Q")
    assert "error" in result.tool_calls[0].result
    assert result.answer == "Sorry"


def test_step_limit_stops_a_loop(make_agent):
    client = FakeClient([reply(calls=[call("echo")]) for _ in range(3)])
    result = make_agent(client, max_steps=3).run("Q")
    assert not result.finished
    assert result.steps == 3


def test_parallel_calls_run_in_one_step(make_agent):
    calls = [call("echo", x=1), call("echo", x=2)]
    client = FakeClient([reply(calls=calls), reply("Done")])
    result = make_agent(client).run("Q")
    assert [c.args["x"] for c in result.tool_calls] == [1, 2]
    assert result.steps == 2
    assert len(client.sent[1][-1].parts) == 2  # both results go back in one message


# --- LangGraph only -------------------------------------------------------------------------


def test_thought_signatures_survive_being_stored_as_plain_data():
    part = types.Part(
        function_call=types.FunctionCall(name="echo", args={}), thought_signature=b"\x00\xff\xfe"
    )
    content = types.Content(role="model", parts=[part])
    assert types.Content.model_validate(to_message(content)) == content


def test_checkpointer_saves_the_state_after_every_node():
    client = FakeClient([reply(calls=[call("echo", x=1)]), reply("Done")])
    agent = GraphAgent(client, "m", [echo_tool()], "system", checkpointer=InMemorySaver())
    agent.run("Q", thread_id="t1")
    history = agent.graph.get_state_history({"configurable": {"thread_id": "t1"}})
    # Newest first: how many messages existed at each saved point.
    assert [len(s.values.get("messages", [])) for s in history] == [4, 3, 2, 1, 0]
