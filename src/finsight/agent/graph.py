"""The same agent as agent.py, built with LangGraph: a graph of nodes that share a state.

START -> model -> (tool calls?) -> tools -> (steps left?) -> model -> ... -> END

With a fast_path function, simple questions are answered before the model is called:
START -> fast_path -> (answered?) -> END, or on to model
"""

import logging
from collections.abc import Callable
from operator import add
from typing import Annotated, Any, TypedDict

from google.genai import types
from langgraph.graph import END, START, StateGraph

from finsight.agent.agent import AgentResult, ToolCallRecord, build_config
from finsight.agent.tools import Tool, execute_tool
from finsight.llm import generate_with_retry, token_counts

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """Everything the agent knows. Nodes return partial updates, which LangGraph merges in.

    Annotated[..., add] is a reducer: the update is ADDED to the old value.
    Without a reducer, the update REPLACES the old value.
    """

    # Memory: grows during the whole conversation. Plain dicts, so checkpoints can store them.
    messages: Annotated[list[dict[str, Any]], add]

    # About the current question only. run() resets these, so they must replace, not add.
    tool_calls: list[dict[str, Any]]
    steps: int
    input_tokens: int
    output_tokens: int
    answer: str


def to_message(content: types.Content) -> dict[str, Any]:
    return content.model_dump(mode="json", exclude_none=True)


def requested_calls(state: AgentState) -> list[types.FunctionCall]:
    """The tool calls in the latest message, if any."""
    content = types.Content.model_validate(state["messages"][-1])
    return [part.function_call for part in content.parts or [] if part.function_call]


def is_question(message: dict[str, Any]) -> bool:
    """A user message with text. (Tool results also have the role "user", but no text.)"""
    return message["role"] == "user" and any("text" in p for p in message.get("parts", []))


def is_final_answer(message: dict[str, Any]) -> bool:
    parts = message.get("parts", [])
    return (
        message["role"] == "model"
        and any("text" in p for p in parts)
        and not any("function_call" in p for p in parts)
    )


def compact_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Earlier turns as just question + final answer; the current turn in full.

    Tool calls and their results are dropped together: a call without its result is invalid.
    """
    start = max(i for i, m in enumerate(messages) if is_question(m))  # the current question
    earlier = [m for m in messages[:start] if is_question(m) or is_final_answer(m)]
    return earlier + messages[start:]


class GraphAgent:
    """Drop-in replacement for GeminiAgent: same arguments, same run() result."""

    def __init__(
        self,
        client,
        model: str,
        tools: list[Tool],
        system_prompt: str,
        max_steps: int = 8,
        temperature: float = 0.1,
        max_retries: int = 3,
        checkpointer=None,  # saves the state after every step, if given
        fast_path: Callable[[str], str | None] | None = None,  # question -> answer, or None
    ) -> None:
        self.client = client
        self.model = model
        self.tools = {tool.name: tool for tool in tools}
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.config = build_config(tools, system_prompt, temperature)

        builder = StateGraph(AgentState)
        builder.add_node("model", self._call_model)
        builder.add_node("tools", self._run_tools)
        self.fast_path = fast_path
        if fast_path is None:
            builder.add_edge(START, "model")
        else:
            builder.add_node("fast_path", self._try_fast_path)
            builder.add_edge(START, "fast_path")
            builder.add_conditional_edges("fast_path", self._after_fast_path, ["model", END])
        builder.add_conditional_edges("model", self._after_model, ["tools", END])
        builder.add_conditional_edges("tools", self._after_tools, ["model", END])
        self.graph = builder.compile(checkpointer=checkpointer)

    # --- nodes: take the state, return only what changed ------------------------------------

    def _try_fast_path(self, state: AgentState) -> dict[str, Any]:
        answer = self.fast_path(state["messages"][-1]["parts"][0]["text"])
        if answer is None:
            return {}
        # Saved like any other answer, so a follow-up question can refer to it.
        content = types.Content(role="model", parts=[types.Part.from_text(text=answer)])
        return {"answer": answer, "messages": [to_message(content)]}

    def _call_model(self, state: AgentState) -> dict[str, Any]:
        contents = [types.Content.model_validate(m) for m in compact_history(state["messages"])]
        response = generate_with_retry(
            self.client, self.model, contents, self.config, self.max_retries
        )
        tokens_in, tokens_out = token_counts(response)
        content = response.candidates[0].content or types.Content(role="model", parts=[])
        return {
            "messages": [to_message(content)],
            "steps": state["steps"] + 1,
            "input_tokens": state["input_tokens"] + tokens_in,
            "output_tokens": state["output_tokens"] + tokens_out,
            "answer": "" if response.function_calls else response.text or "",
        }

    def _run_tools(self, state: AgentState) -> dict[str, Any]:
        records, parts = [], []
        for call in requested_calls(state):
            args = dict(call.args or {})
            output = execute_tool(self.tools, call.name, args)
            logger.info(
                "Tool %s(%s) -> %s", call.name, args, "error" if "error" in output else "ok"
            )
            records.append({"name": call.name, "args": args, "result": output})
            parts.append(
                types.Part.from_function_response(name=call.name, response=output, id=call.id)
            )
        message = to_message(types.Content(role="user", parts=parts))
        return {"messages": [message], "tool_calls": state["tool_calls"] + records}

    # --- edges: look at the state, return the name of the next node --------------------------

    def _after_fast_path(self, state: AgentState) -> str:
        return END if state["answer"] else "model"

    def _after_model(self, state: AgentState) -> str:
        return "tools" if requested_calls(state) else END

    def _after_tools(self, state: AgentState) -> str:
        return "model" if state["steps"] < self.max_steps else END

    # ----------------------------------------------------------------------------------------

    def run(self, question: str, thread_id: str = "default") -> AgentResult:
        """Answer a question. With a checkpointer, the same thread_id continues a conversation."""
        question_message = types.Content(role="user", parts=[types.Part.from_text(text=question)])
        state = self.graph.invoke(
            {
                "messages": [to_message(question_message)],
                "tool_calls": [],
                "steps": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "answer": "",
            },
            {
                "configurable": {"thread_id": thread_id},  # which saved run a checkpoint is for
                # LangGraph's own safety net. Ours (_after_tools) stops first, without an error.
                "recursion_limit": 2 * self.max_steps + 5,
            },
        )
        finished = not requested_calls(state) and state["messages"][-1].get("role") == "model"
        return AgentResult(
            answer=state["answer"]
            if finished
            else f"Stopped after {self.max_steps} steps without a final answer.",
            tool_calls=[ToolCallRecord(**call) for call in state["tool_calls"]],
            steps=state["steps"],
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
            finished=finished,
        )
