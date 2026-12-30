"""Tests for conversation memory, with a fake Gemini client."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_agent import FakeClient, call, echo_tool, reply

from finsight.agent.chat import ChatSession
from finsight.agent.graph import GraphAgent, compact_history
from finsight.agent.sources import SourceLog


def make_chat(client, **kwargs):
    agent = GraphAgent(client, "m", [echo_tool()], "system", checkpointer=InMemorySaver(), **kwargs)
    return ChatSession(agent, SourceLog())


def texts(contents):
    return [part.text for content in contents for part in content.parts if part.text]


def test_follow_up_sees_earlier_question_and_answer():
    client = FakeClient([reply("A1"), reply("A2")])
    chat = make_chat(client)
    chat.ask("Q1")
    chat.ask("Q2")
    assert texts(client.sent[1]) == ["Q1", "A1", "Q2"]


def test_reset_forgets():
    client = FakeClient([reply("A1"), reply("A2")])
    chat = make_chat(client)
    chat.ask("Q1")
    chat.reset()
    chat.ask("Q2")
    assert texts(client.sent[1]) == ["Q2"]


def test_old_tool_results_are_not_sent_again():
    client = FakeClient([reply(calls=[call("echo", x=1)]), reply("A1"), reply("A2")])
    chat = make_chat(client)
    chat.ask("Q1")
    chat.ask("Q2")
    assert len(client.sent[1]) == 3  # same question: question, tool call, tool result
    assert texts(client.sent[2]) == ["Q1", "A1", "Q2"]
    assert len(client.sent[2]) == 3  # next question: the tool call and result are gone


def test_counters_and_step_limit_start_over_for_each_question():
    turn = [reply(calls=[call("echo")]), reply("Done")]
    chat = make_chat(FakeClient(turn * 3), max_steps=2)
    results = [chat.ask(f"Q{n}") for n in range(3)]
    assert [(r.steps, len(r.tool_calls), r.input_tokens) for r in results] == [(2, 1, 200)] * 3
    assert all(r.finished for r in results)


def test_unfinished_turn_does_not_break_the_next_one():
    client = FakeClient([reply(calls=[call("echo")]), reply("A2")])
    chat = make_chat(client, max_steps=1)
    assert not chat.ask("Q1").finished
    assert chat.ask("Q2").answer == "A2"
    assert texts(client.sent[1]) == ["Q1", "Q2"]


def test_failed_model_call_does_not_break_the_conversation():
    client = FakeClient([])  # no replies left: raises, like a network error
    chat = make_chat(client)
    with pytest.raises(IndexError):
        chat.ask("Q1")
    client.replies = [reply("A2")]
    assert chat.ask("Q2").answer == "A2"


def test_fast_path_answers_without_the_model_and_is_remembered():
    client = FakeClient([reply("A2")])
    chat = make_chat(client, fast_path=lambda q: "Fast [F1]." if q == "easy" else None)
    first = chat.ask("easy")
    assert (first.answer, first.steps, first.finished) == ("Fast [F1].", 0, True)
    assert client.sent == []
    assert chat.ask("hard").answer == "A2"
    assert texts(client.sent[0]) == ["easy", "Fast [F1].", "hard"]


def test_compact_history_leaves_a_single_turn_alone():
    messages = [{"role": "user", "parts": [{"text": "Q"}]}]
    assert compact_history(messages) == messages
