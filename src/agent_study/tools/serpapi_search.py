"""SerpApi-backed configurable search tool for live web results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from serpapi import SerpApiClient

from utils.config import load_config

_API_KEY = "SERPAPI_API_KEY"
_ENGINE = "SERPAPI_ENGINE"
_SUPPORTED_ENGINES = {"google", "baidu", "bing"}


class SearchError(RuntimeError):
    """Raised when SerpApi cannot provide usable search results."""


class SerpApiSearch:
    """Search a configured engine through SerpApi and return compact results."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        engine: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0")
        if api_key is None:
            config = load_config((_API_KEY, _ENGINE))
            api_key = config.get(_API_KEY)
            engine = engine or config.get(_ENGINE)
        self._api_key = api_key.strip() if api_key else ""
        self.engine = (engine or "google").strip().lower()
        if self.engine not in _SUPPORTED_ENGINES:
            raise ValueError(
                f"Unsupported SerpApi engine {self.engine!r}; choose from "
                f"{', '.join(sorted(_SUPPORTED_ENGINES))}"
            )
        self._timeout = timeout

    def search(
        self,
        query: str,
        *,
        num_results: int = 5,
        location: str | None = None,
        language: str = "en",
        country: str = "us",
        engine: str | None = None,
    ) -> dict[str, Any]:
        """Run a live search and return organic results plus answer snippets.

        Args:
            query: Search terms or a natural-language question.
            num_results: Maximum number of organic results to return (1-10).
            location: Optional SerpApi location, such as ``Austin,Texas``.
            language: Two-letter language code supported by the selected engine.
            country: Two-letter country code used to localize results when supported.
            engine: Optional engine override: ``google``, ``baidu``, or ``bing``.
        """
        if not self._api_key:
            raise ValueError(
                "SERPAPI_API_KEY is required; add it to the project config file "
                "or set it as an environment variable"
            )
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        if not 1 <= num_results <= 10:
            raise ValueError("num_results must be between 1 and 10")
        if len(language) != 2 or not language.isalpha():
            raise ValueError("language must be a two-letter code")
        if len(country) != 2 or not country.isalpha():
            raise ValueError("country must be a two-letter code")
        selected_engine = (engine or self.engine).strip().lower()
        if selected_engine not in _SUPPORTED_ENGINES:
            raise ValueError(
                f"Unsupported SerpApi engine {selected_engine!r}; choose from "
                f"{', '.join(sorted(_SUPPORTED_ENGINES))}"
            )

        params: dict[str, Any] = {
            "engine": selected_engine,
            "q": normalized_query,
            "api_key": self._api_key,
            "num": num_results,
            "hl": language.lower(),
            "gl": country.lower(),
            "timeout": self._timeout,
        }
        if location and location.strip():
            params["location"] = location.strip()

        response = SerpApiClient(params, timeout=self._timeout).get_dict()
        if response.get("error"):
            raise SearchError(f"SerpApi 搜索失败：{response['error']}")

        # Prefer direct answers from Google's answer box or knowledge graph.
        # Only fall back to organic snippets when neither has usable content.
        answer_box = response.get("answer_box")
        if isinstance(answer_box, Mapping):
            answer = self._extract_answer_box(answer_box)
            if answer:
                return {
                    "query": normalized_query,
                    "answer": answer,
                    "answer_type": "answer_box",
                    "source": self._source_from(answer_box),
                    "results": [],
                }

        knowledge_graph = response.get("knowledge_graph")
        if isinstance(knowledge_graph, Mapping):
            answer = self._extract_knowledge_graph(knowledge_graph)
            if answer:
                return {
                    "query": normalized_query,
                    "answer": answer,
                    "answer_type": "knowledge_graph",
                    "source": self._source_from(knowledge_graph),
                    "results": [],
                }

        results = [
            {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "source": item.get("source", ""),
            }
            for item in response.get("organic_results", [])[:3]
        ]
        if not results:
            raise SearchError(
                f"SerpApi 搜索未返回可用结果（engine={selected_engine}, query={normalized_query!r}）"
            )
        return {
            "query": normalized_query,
            "answer": None,
            "answer_type": "organic_results",
            "results": results,
        }

    @staticmethod
    def _source_from(card: Mapping[str, Any]) -> dict[str, str] | None:
        """Extract a citation from a SerpApi answer card, if available."""
        source = card.get("source")
        if isinstance(source, Mapping):
            link = source.get("link") or source.get("url")
            name = source.get("name") or source.get("title")
            if link or name:
                return {"name": str(name or ""), "url": str(link or "")}
        link = card.get("link")
        if isinstance(link, str) and link:
            return {"name": str(card.get("title") or ""), "url": link}
        return None

    @classmethod
    def _extract_answer_box(cls, answer_box: Mapping[str, Any]) -> str | None:
        """Normalize common SerpApi answer-box formats into concise text."""
        for key in ("answer", "snippet", "snippet_highlighted_words", "highlight"):
            value = answer_box.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, list):
                parts = [str(part).strip() for part in value if str(part).strip()]
                if parts:
                    return " ".join(parts)

        title = answer_box.get("title")
        link = answer_box.get("link")
        if isinstance(title, str) and title.strip() and isinstance(link, str):
            return f"{title.strip()} ({link})"
        return None

    @staticmethod
    def _extract_knowledge_graph(
        knowledge_graph: Mapping[str, Any],
    ) -> str | None:
        """Collect useful facts from common knowledge-graph fields."""
        parts: list[str] = []
        title = knowledge_graph.get("title")
        description = knowledge_graph.get("description")
        if isinstance(title, str) and title.strip():
            parts.append(title.strip())
        if isinstance(description, str) and description.strip():
            parts.append(description.strip())

        for key in ("type", "address", "founder", "founded", "headquarters"):
            value = knowledge_graph.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(f"{key}: {value.strip()}")
        for attribute in knowledge_graph.get("attributes", []) or []:
            if isinstance(attribute, Mapping):
                name, value = attribute.get("name"), attribute.get("value")
                if name and value:
                    parts.append(f"{name}: {value}")
        return "\n".join(parts) if parts else None

    def register(self, tool_manager: Any) -> None:
        """Register this search function with a compatible ``ToolManager``."""
        tool_manager.register(
            name="search_web",
            description=(
                f"通过 SerpApi 使用已配置的 {self.engine} 搜索引擎搜索实时网页，"
                "优先返回答案摘要框或知识图谱中的直接答案；若无可用直接答案，"
                "则返回前三条常规搜索结果的摘要和链接。"
                "当用户询问近期事件、时效性信息，或明确要求联网搜索时使用此工具。"
                "可按需指定 google、baidu 或 bing；请提供明确、聚焦的查询词，"
                "也可以指定语言、国家或地区位置。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "明确、聚焦的搜索关键词或自然语言问题",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "最多返回的搜索结果数量，范围为 1 到 10",
                    },
                    "location": {
                        "type": "string",
                        "description": "可选的 SerpApi 地区位置，例如 Austin,Texas",
                    },
                    "language": {
                        "type": "string",
                        "description": "两字母语言代码，例如 en 或 zh",
                    },
                    "country": {
                        "type": "string",
                        "description": "两字母国家代码，例如 us 或 cn",
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["google", "baidu", "bing"],
                        "description": "搜索引擎，可选 google、baidu 或 bing；默认使用配置中的引擎",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=self._handle_tool_call,
        )

    def _handle_tool_call(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.search(
            args["query"],
            num_results=args.get("num_results", 5),
            location=args.get("location"),
            language=args.get("language", "en"),
            country=args.get("country", "us"),
            engine=args.get("engine"),
        )


def register_serpapi_search(tool_manager: Any, **options: Any) -> SerpApiSearch:
    """Create a SerpApi search tool, register it, and return the instance."""
    search_tool = SerpApiSearch(**options)
    search_tool.register(tool_manager)
    return search_tool
