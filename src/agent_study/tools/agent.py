"""A small tool-calling loop that connects a model to a ToolManager."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from agent_study.models import LLMClient
from agent_study.tools.manager import ToolManager


class AgentStepLimitError(RuntimeError):
    """Raised when the agent does not finish within its configured step limit."""


class Agent:
    """Run a model/tool loop using OpenAI-compatible function calling."""

    def __init__(
        self,
        model: LLMClient,
        tools: ToolManager,
        *,
        system_prompt: str = "You are a helpful assistant.",
        max_steps: int = 8,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def invoke(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """Run until the model returns a final text response or max_steps is hit."""
        conversation: list[dict[str, Any]] = [dict(message) for message in messages]
        if not conversation or conversation[0].get("role") != "system":
            conversation.insert(0, {"role": "system", "content": self.system_prompt})

        tool_schemas = self.tools.list_tools()
        for _ in range(self.max_steps):
            response = self.model.chat(conversation, tools=tool_schemas or None)
            message = response.choices[0].message
            conversation.append(message.model_dump(exclude_none=True))
            tool_calls = message.tool_calls or []
            if not tool_calls:
                return message.content or ""

            for call in tool_calls:
                try:
                    result = self.tools.execute(
                        call.function.name, call.function.arguments
                    )
                    tool_content = self._serialize_result(result)
                except Exception as error:
                    # Return a concise tool failure to the model; do not expose a traceback.
                    tool_content = json.dumps(
                        {"error": f"{type(error).__name__}: {error}"},
                        ensure_ascii=False,
                    )
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": tool_content,
                    }
                )

        raise AgentStepLimitError(
            f"Agent reached its maximum of {self.max_steps} model steps"
        )

    @staticmethod
    def _serialize_result(result: Any) -> str:
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)
