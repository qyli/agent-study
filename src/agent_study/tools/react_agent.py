"""Text-based ReAct agent using the project's generic tool registry."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from agent_study.models import LLMClient
from agent_study.tools.manager import ToolManager
from agent_study.tools.react_parser import ReactOutputParseError, ReactOutputParser

REACT_PROMPT_TEMPLATE = """请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一:
- `{{tool_name}}[{{tool_input}}]`:调用一个可用工具。
- `Finish[最终答案]`:当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""


class ReactAgentError(RuntimeError):
    """Raised when the ReAct model output cannot be followed safely."""


class ReactAgent:
    """Run a Thought/Action/Observation loop until the model returns Finish."""

    def __init__(
        self,
        model: LLMClient,
        tools: ToolManager,
        *,
        max_steps: int = 8,
        max_tool_input_length: int = 4000,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if max_tool_input_length < 1:
            raise ValueError("max_tool_input_length must be at least 1")
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.max_tool_input_length = max_tool_input_length
        self.output_parser = ReactOutputParser()

    def invoke(self, question: str) -> str:
        """Answer a question by reasoning over bounded tool interactions."""
        if not question.strip():
            raise ValueError("question must not be empty")

        history: list[str] = []
        tools_description = self._format_tools()
        for _ in range(self.max_steps):
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=tools_description,
                question=question.strip(),
                history="\n".join(history) if history else "（暂无）",
            )
            response = self.model.chat([{"role": "user", "content": prompt}])
            output = response.choices[0].message.content or ""
            try:
                parsed_output = self.output_parser.parse(output)
            except ReactOutputParseError as error:
                raise ReactAgentError(str(error)) from error

            if parsed_output.action_type == "finish":
                return parsed_output.final_answer or ""

            tool_name = parsed_output.tool_name
            raw_input = parsed_output.tool_input or ""
            assert tool_name is not None
            if len(raw_input) > self.max_tool_input_length:
                observation: Any = {
                    "error": f"工具输入超过 {self.max_tool_input_length} 个字符"
                }
            else:
                try:
                    tool_input = self._parse_tool_input(raw_input)
                    observation = self.tools.execute(tool_name, tool_input)
                except Exception as error:
                    observation = {"error": f"{type(error).__name__}: {error}"}

            history.append(f"Action: {tool_name}[{raw_input}]\nObservation: {self._serialize(observation)}")

        raise ReactAgentError(
            f"ReactAgent reached its maximum of {self.max_steps} model steps without Finish"
        )

    def _format_tools(self) -> str:
        entries = []
        for tool in self.tools.tools:
            schema = json.dumps(tool.parameters, ensure_ascii=False)
            entries.append(
                f"- {tool.name}: {tool.description}\n  参数格式: {schema}"
            )
        return "\n".join(entries) if entries else "（当前没有注册可用工具）"

    @staticmethod
    def _parse_tool_input(raw_input: str) -> Mapping[str, Any]:
        try:
            parsed = json.loads(raw_input)
        except json.JSONDecodeError as error:
            raise ReactAgentError(
                "工具输入必须是 JSON 对象，例如 {\"query\": \"...\"}"
            ) from error
        if not isinstance(parsed, dict):
            raise ReactAgentError("工具输入必须是 JSON 对象")
        return parsed

    @staticmethod
    def _serialize(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(
            value, ensure_ascii=False, default=str
        )
