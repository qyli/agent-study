"""OpenAI-compatible chat model client for OpenAI and local Ollama APIs.

Configuration is loaded from environment variables first, then from the
project's ``config`` file or ``~/config``. The config file uses TOML string
assignments, for example::

    LLM_PROVIDER = "openai"
    LLM_MODEL = "your-model-name"
    OPENAI_API_KEY = "your-api-key"
    LLM_TEMPERATURE = "0.2"
    LLM_MAX_TOKENS = "1024"

For local Ollama, set ``LLM_PROVIDER = "ollama"``, ``LLM_MODEL`` to a model
installed in Ollama, and optionally ``OLLAMA_BASE_URL`` (default:
``http://localhost:11434/v1``).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal
from urllib.parse import urlparse

from openai import DefaultHttpx2Client, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from utils.config import load_config

_PROVIDER = "LLM_PROVIDER"
_MODEL = "LLM_MODEL"
_API_KEY = "OPENAI_API_KEY"
_OPENAI_BASE_URL = "OPENAI_BASE_URL"
_OLLAMA_BASE_URL = "OLLAMA_BASE_URL"
_TEMPERATURE = "LLM_TEMPERATURE"
_MAX_TOKENS = "LLM_MAX_TOKENS"
_TIMEOUT = "LLM_TIMEOUT"
_MAX_RETRIES = "LLM_MAX_RETRIES"
_CONFIG_KEYS = (
    _PROVIDER,
    _MODEL,
    _API_KEY,
    _OPENAI_BASE_URL,
    _OLLAMA_BASE_URL,
    _TEMPERATURE,
    _MAX_TOKENS,
    _TIMEOUT,
    _MAX_RETRIES,
)


class LLMClient:
    """Call a configured OpenAI or Ollama chat model with the OpenAI SDK."""

    def __init__(self, config: Mapping[str, str] | None = None) -> None:
        self._config = dict(config) if config is not None else load_config(_CONFIG_KEYS)
        provider = self._config.get(_PROVIDER, "openai").strip().lower()
        if provider not in {"openai", "ollama"}:
            raise ValueError(
                f"Unsupported LLM_PROVIDER {provider!r}; expected 'openai' or 'ollama'"
            )
        self.provider: Literal["openai", "ollama"] = provider  # type: ignore[assignment]

        self.model = self._config.get(_MODEL, "").strip()
        if not self.model:
            raise ValueError("LLM_MODEL is required in the config file or environment")

        timeout = self._read_float(_TIMEOUT, default=60.0)
        max_retries = self._read_int(_MAX_RETRIES, default=2)
        if timeout <= 0:
            raise ValueError("LLM_TIMEOUT must be greater than 0")
        if max_retries < 0:
            raise ValueError("LLM_MAX_RETRIES must be 0 or greater")

        if self.provider == "openai":
            api_key = self._config.get(_API_KEY, "").strip()
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER='openai'")
            client_options: dict[str, Any] = {
                "api_key": api_key,
                "timeout": timeout,
                "max_retries": max_retries,
            }
            base_url = self._config.get(_OPENAI_BASE_URL, "").strip()
            if base_url:
                client_options["base_url"] = base_url
        else:
            base_url = self._config.get(
                _OLLAMA_BASE_URL, "http://localhost:11434/v1"
            ).strip()
            client_options = {
                # Ollama's OpenAI-compatible endpoint does not require an API key.
                "api_key": self._config.get(_API_KEY, "ollama").strip() or "ollama",
                "base_url": base_url,
                "timeout": timeout,
                "max_retries": max_retries,
            }
            if urlparse(base_url).hostname in {"localhost", "127.0.0.1", "::1"}:
                # Local Ollama should not inherit HTTP(S)/SOCKS proxy settings.
                client_options["http_client"] = DefaultHttpx2Client(trust_env=False)

        self._client = OpenAI(**client_options)
        self._temperature = self._read_optional_float(_TEMPERATURE)
        self._max_tokens = self._read_optional_int(_MAX_TOKENS)

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
    ) -> ChatCompletion:
        """Send chat messages and return the SDK's ChatCompletion response.

        ``temperature`` and ``max_tokens`` override the corresponding config
        values for this call. OpenAI receives ``max_completion_tokens``;
        Ollama receives ``max_tokens`` for compatibility with its endpoint.
        ``tools`` and ``tool_choice`` enable OpenAI-compatible function calling.
        """
        request = self._build_chat_request(messages, temperature, max_tokens)
        if tools is not None:
            request["tools"] = list(tools)
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        return self._client.chat.completions.create(**request)

    def stream_chat(
        self, messages: Sequence[Mapping[str, Any]]
    ) -> Iterator[ChatCompletionChunk]:
        """Stream chat response chunks as the model generates them."""
        request = self._build_chat_request(messages, None, None)
        return self._client.chat.completions.create(**request, stream=True)

    def _build_chat_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {"model": self.model, "messages": list(messages)}
        selected_temperature = temperature if temperature is not None else self._temperature
        selected_max_tokens = max_tokens if max_tokens is not None else self._max_tokens
        if selected_temperature is not None:
            request["temperature"] = selected_temperature
        if selected_max_tokens is not None:
            token_parameter = (
                "max_completion_tokens" if self.provider == "openai" else "max_tokens"
            )
            request[token_parameter] = selected_max_tokens
        return request

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _read_optional_float(self, key: str) -> float | None:
        value = self._config.get(key)
        if value is None or not value.strip():
            return None
        try:
            return float(value)
        except ValueError as error:
            raise ValueError(f"{key} must be a number") from error

    def _read_optional_int(self, key: str) -> int | None:
        value = self._config.get(key)
        if value is None or not value.strip():
            return None
        try:
            parsed = int(value)
        except ValueError as error:
            raise ValueError(f"{key} must be an integer") from error
        if parsed <= 0:
            raise ValueError(f"{key} must be greater than 0")
        return parsed

    def _read_float(self, key: str, *, default: float) -> float:
        value = self._config.get(key)
        if value is None or not value.strip():
            return default
        try:
            return float(value)
        except ValueError as error:
            raise ValueError(f"{key} must be a number") from error

    def _read_int(self, key: str, *, default: int) -> int:
        value = self._config.get(key)
        if value is None or not value.strip():
            return default
        try:
            return int(value)
        except ValueError as error:
            raise ValueError(f"{key} must be an integer") from error
