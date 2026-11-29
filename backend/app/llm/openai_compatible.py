import json
from typing import Any

import httpx

from app.llm.types import ChatMessage, Completion, LLMError, ToolCall, ToolSpec


class OpenAICompatibleChat:
    """Chat completions against any OpenAI-compatible base URL.

    That includes OpenAI, Azure-style gateways, Ollama, and vLLM. Tool calls
    use the standard ``tools`` payload. httpx keeps the dependency surface
    smaller than the official SDK and works with servers that only implement
    the public REST shape.
    """

    def __init__(self, *, api_key: str | None, base_url: str, model: str) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client = httpx.AsyncClient(timeout=90.0)

    async def complete(
        self,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [encode_message(message) for message in messages],
            "temperature": 0,
        }
        if "api.openai.com" in self._base_url:
            payload["max_completion_tokens"] = 1200
        else:
            payload["max_tokens"] = 1200
        if tools:
            payload["tools"] = [encode_tool(tool) for tool in tools]
            payload["tool_choice"] = "auto"
        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenAI-compatible chat request failed: {exc}") from exc
        try:
            return decode_completion(response.json())
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError("OpenAI-compatible chat response was not understood") from exc

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers


class OpenAICompatibleEmbeddings:
    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        dimensions: int,
    ) -> None:
        self.dimensions = dimensions
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client = httpx.AsyncClient(timeout=90.0)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            vectors.extend(await self._embed_batch(texts[start : start + 64]))
        return vectors

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self._model, "input": texts, "dimensions": self.dimensions}
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = await self._client.post(
                f"{self._base_url}/embeddings",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
            rows = sorted(body["data"], key=lambda item: item["index"])
        except (httpx.HTTPError, KeyError, TypeError) as exc:
            raise LLMError(f"OpenAI-compatible embedding request failed: {exc}") from exc
        return [row["embedding"] for row in rows]


def encode_message(message: ChatMessage) -> dict[str, Any]:
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ],
        }
    return {"role": message.role, "content": message.content}


def encode_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def decode_completion(payload: dict[str, Any]) -> Completion:
    message = payload["choices"][0]["message"]
    content = message.get("content") or ""
    tool_calls: list[ToolCall] = []
    for index, raw in enumerate(message.get("tool_calls") or []):
        function = raw.get("function") or {}
        arguments = _parse_arguments(function.get("arguments"))
        tool_calls.append(
            ToolCall(
                id=raw.get("id") or f"call_{index}",
                name=function.get("name") or "",
                arguments=arguments,
            )
        )
    return Completion(content=content, tool_calls=tool_calls)


def _parse_arguments(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"raw": raw}
    if isinstance(parsed, dict):
        return parsed
    return {"raw": raw}
