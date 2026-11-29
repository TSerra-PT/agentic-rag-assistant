import asyncio
import json
from typing import Any

from app.llm.types import ChatMessage, Completion, LLMError, ToolCall, ToolSpec

TITAN_V2_DIMENSIONS = frozenset({256, 512, 1024})


class BedrockChat:
    """AWS Bedrock Converse API, with tool use.

    Credentials come from the standard boto3 chain (environment, shared
    config, or an instance role). Nothing in this repo supplies keys.
    """

    def __init__(self, *, region: str, model_id: str) -> None:
        self._region = region
        self._model_id = model_id
        self._client: Any = None

    async def complete(
        self,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        system, converse_messages = encode_converse_messages(messages)
        kwargs: dict[str, Any] = {
            "modelId": self._model_id,
            "messages": converse_messages,
            "inferenceConfig": {"temperature": 0.0, "maxTokens": 1200},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if tools:
            kwargs["toolConfig"] = {"tools": [encode_bedrock_tool(tool) for tool in tools]}
        try:
            response = await asyncio.to_thread(self._runtime().converse, **kwargs)
        except Exception as exc:
            raise LLMError(f"Bedrock Converse request failed: {exc}") from exc
        return decode_converse(response)

    async def aclose(self) -> None:
        return None

    def _runtime(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=self._region)
        return self._client


class BedrockEmbeddings:
    def __init__(self, *, region: str, model_id: str, dimensions: int) -> None:
        self.dimensions = dimensions
        self._region = region
        self._model_id = model_id
        self._client: Any = None
        if "titan-embed-text-v2" in model_id and dimensions not in TITAN_V2_DIMENSIONS:
            raise LLMError(
                "Bedrock Titan Text Embeddings v2 supports dimensions 256, 512, or 1024. "
                "Set EMBEDDING_DIMENSIONS before the first migration and re-index."
            )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vectors.append(await asyncio.to_thread(self._embed_one, text))
        return vectors

    async def aclose(self) -> None:
        return None

    def _embed_one(self, text: str) -> list[float]:
        if "titan-embed-text-v2" in self._model_id:
            body: dict[str, Any] = {
                "inputText": text,
                "dimensions": self.dimensions,
                "normalize": True,
            }
        else:
            body = {"inputText": text}
        try:
            response = self._runtime().invoke_model(
                modelId=self._model_id,
                body=json.dumps(body),
                accept="application/json",
                contentType="application/json",
            )
            payload = json.loads(response["body"].read())
        except Exception as exc:
            raise LLMError(f"Bedrock embedding request failed: {exc}") from exc
        embedding = payload.get("embedding")
        if not isinstance(embedding, list):
            raise LLMError("Bedrock embedding response did not include a vector")
        return [float(value) for value in embedding]

    def _runtime(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=self._region)
        return self._client


def encode_converse_messages(messages: list[ChatMessage]) -> tuple[str, list[dict[str, Any]]]:
    system_parts = [message.content for message in messages if message.role == "system"]
    encoded: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tools() -> None:
        if pending_tool_results:
            encoded.append({"role": "user", "content": list(pending_tool_results)})
            pending_tool_results.clear()

    for message in messages:
        if message.role == "system":
            continue
        if message.role == "tool":
            pending_tool_results.append(
                {
                    "toolResult": {
                        "toolUseId": message.tool_call_id,
                        "content": [{"text": message.content}],
                    }
                }
            )
            continue
        flush_tools()
        if message.role == "user":
            encoded.append({"role": "user", "content": [{"text": message.content}]})
            continue
        content: list[dict[str, Any]] = []
        if message.content:
            content.append({"text": message.content})
        for call in message.tool_calls or []:
            content.append(
                {
                    "toolUse": {
                        "toolUseId": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                }
            )
        encoded.append({"role": "assistant", "content": content or [{"text": ""}]})
    flush_tools()
    return "\n\n".join(system_parts), encoded


def encode_bedrock_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "toolSpec": {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": {"json": tool.parameters},
        }
    }


def decode_converse(response: dict[str, Any]) -> Completion:
    content = response["output"]["message"]["content"]
    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in content:
        if "text" in block:
            texts.append(block["text"])
        if "toolUse" in block:
            use = block["toolUse"]
            arguments = use.get("input") if isinstance(use.get("input"), dict) else {}
            tool_calls.append(
                ToolCall(
                    id=use.get("toolUseId") or f"call_{len(tool_calls)}",
                    name=use.get("name") or "",
                    arguments=arguments,
                )
            )
    return Completion(content="".join(texts), tool_calls=tool_calls)
