"""Tests for the agent loop, with a fake Gemini client: no API calls, no cost."""

from types import SimpleNamespace

from google.genai import types

from finsight.agent.agent import GeminiAgent
from finsight.agent.tools import Tool


def reply(text=None, calls=None):
    """A fake response with the attributes the agent reads."""
    return SimpleNamespace(
        text=text,
        function_calls=calls,
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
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


def make_agent(client, **kwargs):
    return GeminiAgent(client, "fake-model", [echo_tool()], "system", **kwargs)


def test_direct_answer_needs_no_tools():
    result = make_agent(FakeClient([reply("Hello")])).run("Hi")
    assert result.answer == "Hello"
    assert result.tool_calls == []
    assert result.steps == 1


def test_tool_call_then_answer():
    client = FakeClient([reply(calls=[call("echo", x=1)]), reply("Done")])
    result = make_agent(client).run("Q")
    assert result.answer == "Done"
    assert result.tool_calls[0].result == {"got": {"x": 1}}
    assert (result.steps, result.input_tokens, result.output_tokens) == (2, 200, 20)
    # Second request = question, the model's tool call turn, and our tool result.
    last = client.sent[1][-1].parts[0].function_response
    assert (last.name, last.response, last.id) == ("echo", {"got": {"x": 1}}, "id-echo")


def test_tool_errors_go_back_to_the_model():
    client = FakeClient([reply(calls=[call("missing")]), reply("Sorry")])
    result = make_agent(client).run("Q")
    assert "error" in result.tool_calls[0].result
    assert result.answer == "Sorry"


def test_step_limit_stops_a_loop():
    client = FakeClient([reply(calls=[call("echo")]) for _ in range(3)])
    result = make_agent(client, max_steps=3).run("Q")
    assert not result.finished
    assert result.steps == 3
