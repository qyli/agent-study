"""Build a LangGraph tool calling graph using project configuration."""

from __future__ import annotations

from typing import Any

from agent_study.tools.manager import ToolManager
from utils.config import load_config


def create_chat_model() -> Any:
    """Create a LangChain chat model using the configured provider."""
    from langchain_openai import ChatOpenAI

    config = load_config((
        "LLM_PROVIDER", "LLM_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL",
        "OLLAMA_BASE_URL", "LLM_TIMEOUT", "LLM_MAX_RETRIES",
        "LLM_TEMPERATURE", "LLM_MAX_TOKENS",
    ))
    provider = config.get("LLM_PROVIDER", "openai").strip().lower()
    model = config.get("LLM_MODEL", "").strip()
    if not model:
        raise ValueError("LLM_MODEL is required")
    options: dict[str, Any] = {"model": model}
    if provider == "ollama":
        options.update(api_key="ollama", base_url=config.get(
            "OLLAMA_BASE_URL", "http://localhost:11434/v1"
        ))
    elif provider == "openai":
        key = config.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("OPENAI_API_KEY is required")
        options["api_key"] = key
        if config.get("OPENAI_BASE_URL"):
            options["base_url"] = config["OPENAI_BASE_URL"]
    else:
        raise ValueError("LLM_PROVIDER must be openai or ollama")
    for key, option, convert in (
        ("LLM_TIMEOUT", "timeout", float),
        ("LLM_MAX_RETRIES", "max_retries", int),
        ("LLM_TEMPERATURE", "temperature", float),
        ("LLM_MAX_TOKENS", "max_tokens", int),
    ):
        if config.get(key, "").strip():
            options[option] = convert(config[key])
    return ChatOpenAI(**options)


def create_graph(tools: ToolManager | None = None, *, model: Any = None) -> Any:
    """Compile a graph that calls the model and registered tools until completion."""
    from langchain_core.messages import SystemMessage
    from langchain_core.tools import StructuredTool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    chat_model = model if model is not None else create_chat_model()

    def adapt_tool(tool: Any) -> Any:
        def execute(**kwargs: Any) -> Any:
            assert tools is not None
            return tools.execute(tool.name, kwargs)

        return StructuredTool.from_function(
            func=execute, name=tool.name, description=tool.description,
            args_schema=tool.parameters,
        )

    adapted = [adapt_tool(tool) for tool in tools.tools] if tools else []
    bound_model = chat_model.bind_tools(adapted) if adapted else chat_model

    def call_model(state: MessagesState) -> dict[str, Any]:
        messages = [
            SystemMessage(content="你是一个有帮助的智能助手。"), *state["messages"]
        ]
        return {"messages": [bound_model.invoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("assistant", call_model)
    graph.add_edge(START, "assistant")
    if adapted:
        graph.add_node("tools", ToolNode(adapted, handle_tool_errors=False))
        graph.add_conditional_edges("assistant", tools_condition, {
            "tools": "tools", END: END,
        })
        graph.add_edge("tools", "assistant")
    else:
        graph.add_edge("assistant", END)
    return graph.compile()
