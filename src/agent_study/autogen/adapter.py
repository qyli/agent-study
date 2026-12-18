"""Build AutoGen agents using the project's model configuration."""

from __future__ import annotations

from typing import Any

from utils.config import load_config


def create_model_client() -> Any:
    """Create an AutoGen OpenAI-compatible model client. Caller must close it."""
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    config = load_config((
        "LLM_PROVIDER", "LLM_MODEL", "OPENAI_API_KEY",
        "OPENAI_BASE_URL", "OLLAMA_BASE_URL",
    ))
    provider = config.get("LLM_PROVIDER", "openai").strip().lower()
    model = config.get("LLM_MODEL", "").strip()
    if not model:
        raise ValueError("LLM_MODEL is required")
    if provider not in {"openai", "ollama"}:
        raise ValueError("LLM_PROVIDER must be openai or ollama")

    options: dict[str, Any] = {"model": model}
    if provider == "ollama":
        options.update(
            api_key="ollama",
            base_url=config.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown",
                "structured_output": False,
            },
        )
    else:
        key = config.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("OPENAI_API_KEY is required")
        options["api_key"] = key
        if config.get("OPENAI_BASE_URL"):
            options["base_url"] = config["OPENAI_BASE_URL"]
    return OpenAIChatCompletionClient(**options)


def create_autogen_agent(
    model_client: Any,
    *,
    name: str = "assistant",
    system_message: str = "你是一个有帮助的智能助手。",
    tools: list[Any] | None = None,
) -> Any:
    """Create an AgentChat AssistantAgent with optional AutoGen tools."""
    from autogen_agentchat.agents import AssistantAgent

    return AssistantAgent(
        name=name,
        model_client=model_client,
        system_message=system_message,
        tools=tools or [],
    )
