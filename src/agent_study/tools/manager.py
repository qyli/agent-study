"""Generic registry and dispatcher for model-callable Python tools."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


class ToolManagerError(ValueError):
    """Raised when a tool definition or tool call is invalid."""


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """A tool's model-facing metadata and Python execution function."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class ToolManager:
    """Register tools, expose their schemas, validate calls, and dispatch them."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    @property
    def tools(self) -> tuple[RegisteredTool, ...]:
        """Return registered tool definitions in registration order."""
        return tuple(self._tools.values())

    def register(
        self,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        handler: Callable[[dict[str, Any]], Any],
    ) -> None:
        """Register a tool with a JSON Schema object and a handler.

        The handler receives one validated dictionary containing the tool
        arguments. Tool names must be unique and use letters, digits, `_` or `-`.
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ToolManagerError(
                "Tool name must be 1-64 characters using letters, digits, '_' or '-'"
            )
        if name in self._tools:
            raise ToolManagerError(f"Tool {name!r} is already registered")
        if not description.strip():
            raise ToolManagerError("Tool description must not be empty")
        if not callable(handler):
            raise ToolManagerError("Tool handler must be callable")

        schema = copy.deepcopy(dict(parameters))
        if schema.get("type") != "object":
            raise ToolManagerError("Tool parameters schema must have type 'object'")
        if not isinstance(schema.get("properties", {}), dict):
            raise ToolManagerError("Tool schema 'properties' must be an object")
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(
            isinstance(item, str) for item in required
        ):
            raise ToolManagerError("Tool schema 'required' must be a list of strings")
        unknown_required = set(required) - set(schema.get("properties", {}))
        if unknown_required:
            raise ToolManagerError(
                f"Required fields missing from properties: {sorted(unknown_required)}"
            )

        self._tools[name] = RegisteredTool(name, description.strip(), schema, handler)

    def unregister(self, name: str) -> None:
        """Remove a registered tool."""
        try:
            del self._tools[name]
        except KeyError as error:
            raise ToolManagerError(f"Tool {name!r} is not registered") from error

    def get(self, name: str) -> RegisteredTool:
        """Get a registered tool by name."""
        try:
            return self._tools[name]
        except KeyError as error:
            raise ToolManagerError(f"Tool {name!r} is not registered") from error

    def list_tools(self) -> list[dict[str, Any]]:
        """Return model-facing OpenAI-compatible function tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": copy.deepcopy(tool.parameters),
                },
            }
            for tool in self._tools.values()
        ]

    def execute(self, name: str, arguments: str | Mapping[str, Any]) -> Any:
        """Validate and execute one model-requested tool call."""
        tool = self.get(name)
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as error:
                raise ToolManagerError(
                    f"Arguments for {name!r} are not valid JSON: {error.msg}"
                ) from error
        else:
            parsed = dict(arguments)
        if not isinstance(parsed, dict):
            raise ToolManagerError(f"Arguments for {name!r} must be a JSON object")

        self._validate_value(tool.parameters, parsed, path="arguments")
        return tool.handler(parsed)

    def _validate_value(self, schema: Mapping[str, Any], value: Any, *, path: str) -> None:
        expected_type = schema.get("type")
        type_checks: dict[str, Callable[[Any], bool]] = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float))
            and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        if expected_type in type_checks and not type_checks[expected_type](value):
            raise ToolManagerError(
                f"{path} must be {expected_type}, got {type(value).__name__}"
            )

        if "enum" in schema and value not in schema["enum"]:
            raise ToolManagerError(f"{path} must be one of {schema['enum']!r}")

        if expected_type == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            missing = set(required) - value.keys()
            if missing:
                raise ToolManagerError(f"{path} missing required fields: {sorted(missing)}")
            if schema.get("additionalProperties") is False:
                extra = value.keys() - properties.keys()
                if extra:
                    raise ToolManagerError(f"{path} has unexpected fields: {sorted(extra)}")
            for key, item in value.items():
                if key in properties:
                    self._validate_value(properties[key], item, path=f"{path}.{key}")

        if expected_type == "array" and "items" in schema:
            for index, item in enumerate(value):
                self._validate_value(schema["items"], item, path=f"{path}[{index}]")
