"""Parser for the plain-text Thought/Action ReAct response format."""

from __future__ import annotations

import re
from dataclasses import dataclass


class ReactOutputParseError(ValueError):
    """Raised when model text does not follow the required ReAct format."""


@dataclass(frozen=True, slots=True)
class ReactOutput:
    """Parsed Thought text and either a tool action or final answer."""

    thought: str
    action_type: str
    tool_name: str | None = None
    tool_input: str | None = None
    final_answer: str | None = None


class ReactOutputParser:
    """Extract Thought and Action from a model's plain-text response."""

    _THOUGHT_RE = re.compile(
        r"(?ms)^\s*Thought\s*:\s*(.*?)\s*(?=^\s*Action\s*:|\Z)"
    )
    _ACTION_RE = re.compile(r"(?m)^\s*Action\s*:\s*(.*?)\s*$")
    _TOOL_RE = re.compile(r"([A-Za-z0-9_-]{1,64})\[(.*)\]", re.DOTALL)

    def parse(self, text: str) -> ReactOutput:
        """Parse text with Thought and Action fields into a structured result."""
        if not isinstance(text, str) or not text.strip():
            raise ReactOutputParseError("模型输出为空")

        thought_match = self._THOUGHT_RE.search(text)
        action_match = self._ACTION_RE.search(text)
        if not thought_match:
            raise ReactOutputParseError("模型输出缺少 Thought: 字段")
        if not action_match:
            raise ReactOutputParseError("模型输出缺少 Action: 字段")

        thought = thought_match.group(1).strip()
        action = action_match.group(1).strip()
        if action.startswith("Finish[") and action.endswith("]"):
            return ReactOutput(
                thought=thought,
                action_type="finish",
                final_answer=action[len("Finish[") : -1].strip(),
            )

        tool_match = self._TOOL_RE.fullmatch(action)
        if not tool_match:
            raise ReactOutputParseError(
                "Action 格式无效，应为 tool_name[tool_input] 或 Finish[最终答案]"
            )
        return ReactOutput(
            thought=thought,
            action_type="tool",
            tool_name=tool_match.group(1),
            tool_input=tool_match.group(2),
        )
