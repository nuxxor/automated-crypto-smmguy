"""
OpenAI-compatible chat client (works with local vLLM / OpenAI-style servers).

This repo uses a local vLLM server that exposes `/chat/completions`.
Centralizing the call logic makes it easier to swap providers and to reuse
timeouts/retry/observability consistently across pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import httpx


Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class ChatResponse:
    content: str
    raw: dict[str, Any]


class OpenAICompatError(RuntimeError):
    """Raised when the OpenAI-compatible endpoint returns an error."""


class OpenAICompatClient:
    """
    Minimal OpenAI-compatible chat client.

    Expects base_url like:
    - http://localhost:8000/v1
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 60.0,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        final_headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            final_headers["Authorization"] = f"Bearer {api_key}"
        if headers:
            final_headers.update(headers)

        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers=final_headers,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "OpenAICompatClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def chat(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> ChatResponse:
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            resp = await self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
        except httpx.HTTPStatusError as e:
            raise OpenAICompatError(f"Chat completion failed: HTTP {e.response.status_code}") from e
        except Exception as e:
            raise OpenAICompatError(f"Chat completion failed: {e}") from e

        try:
            content = data["choices"][0]["message"]["content"]
        except Exception as e:
            raise OpenAICompatError("Unexpected chat completion response shape") from e

        if not isinstance(content, str):
            raise OpenAICompatError("Chat completion content is not a string")

        return ChatResponse(content=content, raw=data)

