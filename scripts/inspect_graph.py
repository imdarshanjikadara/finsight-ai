"""Look inside the LangGraph agent, with a scripted fake model: no API calls, no cost.

Run: uv run python scripts/inspect_graph.py
"""

from types import SimpleNamespace

from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver

from finsight.agent.graph import GraphAgent
from finsight.agent.sources import SourceLog
from finsight.agent.tools import calculator_tools


class ScriptedModel:
    """Asks for one calculation, then answers."""

    def __init__(self) -> None:
        self.models = self
        call = types.FunctionCall(
            id="1", name="calculate", args={"expression": "101832 / 281724 * 100"}
        )
        self.turns = [types.Part(function_call=call), types.Part(text="The margin is 36.15% [C1].")]

    def generate_content(self, model, contents, config):
        part = self.turns.pop(0)
        return SimpleNamespace(
            text=part.text,
            function_calls=[part.function_call] if part.function_call else None,
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
            usage_metadata=None,
        )


agent = GraphAgent(
    ScriptedModel(), "fake", calculator_tools(SourceLog()), "system", checkpointer=InMemorySaver()
)

print("=== 1. The graph, as a Mermaid diagram (paste into https://mermaid.live) ===")
print(agent.graph.get_graph().draw_mermaid())

result = agent.run("What was Microsoft's net margin?", thread_id="demo")
print("=== 2. The answer ===")
print(result.answer)

print("\n=== 3. The saved checkpoints, oldest first ===")
history = list(agent.graph.get_state_history({"configurable": {"thread_id": "demo"}}))
for snapshot in reversed(history):
    values = snapshot.values
    print(
        f"step {snapshot.metadata['step']:>2} | messages: {len(values.get('messages', []))} | "
        f"model calls: {values.get('steps', 0)} | tool calls: {len(values.get('tool_calls', []))} "
        f"| next: {', '.join(snapshot.next) or 'END'}"
    )
