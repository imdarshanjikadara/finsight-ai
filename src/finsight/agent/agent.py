"""A tool-calling agent: the model asks for tools, our code runs them, until it can answer."""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from google.genai import errors, types

from finsight.agent.tools import Tool, execute_tool

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a financial analyst assistant. You answer questions about these \
companies using their SEC filings: {tickers}.
Today's date is {today}. "Latest" and "last N years" mean the most recent periods in the data.

Tools:
- get_financials: reported numbers (revenue, income, assets, EPS, ...).
- search_filings: passages from 10-K text: explanations, risks, strategy.
- calculate: exact arithmetic.
A question can need several tools, and you may search more than once with different queries.

Rules:
1. Use only what the tools return. Never state a figure or claim from memory, and do not fill
   gaps from general knowledge.
2. Take numbers from get_financials. If it doesn't have the metric, a figure stated in a
   passage is acceptable: say it comes from the filing text.
3. Do every calculation with the calculate tool, never in your head.
4. End every sentence that uses tool data with the source_id(s) it came from, like [F1],
   [S2][S3] or [C1]. Never invent an id.
5. Fiscal years are labelled by the calendar year in which they end
   (Microsoft's fiscal 2025 ended on 2025-06-30).
6. For each figure, give the company, fiscal year or period end date, and units.
7. If a tool returns an error or nothing useful, say so, or retry with other words or fewer
   filters. Do not guess.
8. If the question needs something your tools can't provide, say what is missing.
9. Be concise. Write plain text: no LaTeX, no Markdown headings."""


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    steps: int = 0  # model calls made
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens
    finished: bool = True  # False if the step limit stopped it


class GeminiAgent:
    """Runs the tool-calling loop ourselves, so every step is visible and controlled."""

    RETRY_CODES = {429, 500, 503}

    def __init__(
        self,
        client,  # a google.genai.Client, or a fake with the same .models.generate_content
        model: str,
        tools: list[Tool],
        system_prompt: str,
        max_steps: int = 8,
        temperature: float = 0.1,
        max_retries: int = 3,
    ) -> None:
        self.client = client
        self.model = model
        self.tools = {tool.name: tool for tool in tools}
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ],
            # The SDK could run Python functions for us. We run them ourselves instead.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def run(self, question: str) -> AgentResult:
        result = AgentResult(answer="")
        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=question)])
        ]
        while result.steps < self.max_steps:
            response = self._generate(contents)
            result.steps += 1
            self._add_usage(result, response)

            calls = response.function_calls or []
            if not calls:  # no tool requested: this is the final answer
                result.answer = response.text or ""
                return result

            # Keep the model's turn exactly as returned (it can carry thought signatures).
            contents.append(response.candidates[0].content)
            parts = []
            for call in calls:
                args = dict(call.args or {})
                output = execute_tool(self.tools, call.name, args)
                logger.info(
                    "Tool %s(%s) -> %s", call.name, args, "error" if "error" in output else "ok"
                )
                result.tool_calls.append(ToolCallRecord(call.name, args, output))
                parts.append(
                    types.Part.from_function_response(name=call.name, response=output, id=call.id)
                )
            contents.append(types.Content(role="user", parts=parts))

        result.finished = False
        result.answer = f"Stopped after {self.max_steps} steps without a final answer."
        return result

    def _generate(self, contents: list[types.Content]):
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.models.generate_content(
                    model=self.model, contents=contents, config=self.config
                )
            except errors.APIError as exc:
                if exc.code not in self.RETRY_CODES or attempt == self.max_retries:
                    raise
                wait = 5 * 2**attempt
                logger.warning("Gemini returned %s; retrying in %ss", exc.code, wait)
                time.sleep(wait)
        raise AssertionError("unreachable")

    @staticmethod
    def _add_usage(result: AgentResult, response) -> None:
        usage = response.usage_metadata
        if usage is None:
            return
        result.input_tokens += usage.prompt_token_count or 0
        result.output_tokens += (usage.candidates_token_count or 0) + (
            usage.thoughts_token_count or 0
        )
