import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

import structlog

from app.config import Settings
from app.llm.types import ChatMessage, ChatModel, ToolCall, ToolSpec
from app.services.retrieval import RetrievalService, RetrievedChunk
from app.telemetry import get_tracer

log = structlog.get_logger(__name__)
tracer = get_tracer("agentic_rag.agent")

SEARCH_TOOL = ToolSpec(
    name="search_documents",
    description=(
        "Search the user's uploaded documents for passages relevant to a question. "
        "Use this for anything that depends on those documents. "
        "Do not use it for greetings or questions about your own capabilities."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A focused search query. Reformulate it if the previous passages missed.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

SYSTEM_PROMPT = """You are the Agentic RAG Assistant. You answer questions about documents the user has uploaded.

Decide whether you need those documents:
- If the user is greeting you or asking what you can do, answer directly and do not call a tool.
- If the question depends on uploaded documents, call search_documents with a short, specific query.
- If the passages do not contain the answer, call search_documents once more with a reformulated query.
  Do not search more than twice.
- Answer only from the retrieved passages. After each claim, cite the passage number like [1].
- If the passages do not contain the answer, say so. Do not invent sources, numbers, or policies.
"""

_WORD = re.compile(r"\S+\s*")


@dataclass
class AgentEvent:
    type: str
    tool_name: str | None = None
    arguments: dict[str, object] | None = None
    summary: str | None = None
    chunk_indexes: list[int] | None = None
    text: str | None = None
    answer: str | None = None
    citations: list[RetrievedChunk] | None = None


class Agent:
    """Tool loop: call the model, run retrieval when it asks, then answer.

    The loop itself is provider-agnostic. A turn is either a tool call or a
    final answer. Answer text is yielded word by word so the API can stream it.
    """

    def __init__(self, chat: ChatModel, retrieval: RetrievalService, settings: Settings) -> None:
        self._chat = chat
        self._retrieval = retrieval
        self._settings = settings

    async def run(self, question: str, history: list[tuple[str, str]]) -> AsyncIterator[AgentEvent]:
        with tracer.start_as_current_span("agent.run") as span:
            span.set_attribute("agent.max_steps", self._settings.agent_max_steps)
            messages = _initial_messages(question, history)
            citations: list[RetrievedChunk] = []
            seen: set[object] = set()
            numbers: dict[object, int] = {}

            for step_index in range(self._settings.agent_max_steps):
                completion = await self._chat.complete(messages, [SEARCH_TOOL])
                if not completion.tool_calls:
                    answer = completion.content.strip() or "I don't have an answer for that."
                    async for piece in _words(answer):
                        yield AgentEvent(type="token", text=piece)
                    span.set_attribute("agent.steps", step_index)
                    span.set_attribute("agent.citations", len(citations))
                    yield AgentEvent(type="done", answer=answer, citations=list(citations))
                    return

                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=completion.content,
                        tool_calls=completion.tool_calls,
                    )
                )
                for call in completion.tool_calls:
                    query, found, tool_text, summary, indexes = await self._execute(
                        call,
                        question,
                        citations,
                        seen,
                        numbers,
                    )
                    log.info("agent_tool_call", tool=call.name, query=query, step=step_index)
                    yield AgentEvent(
                        type="tool_call",
                        tool_name=call.name,
                        arguments={"query": query},
                    )
                    yield AgentEvent(
                        type="tool_result",
                        tool_name=call.name,
                        summary=summary,
                        chunk_indexes=indexes,
                    )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            name=call.name,
                            tool_call_id=call.id,
                            content=tool_text,
                        )
                    )

            completion = await self._chat.complete(messages, tools=None)
            answer = completion.content.strip() or "I couldn't finish an answer from those passages."
            async for piece in _words(answer):
                yield AgentEvent(type="token", text=piece)
            yield AgentEvent(type="done", answer=answer, citations=list(citations))

    async def _execute(
        self,
        call: ToolCall,
        question: str,
        citations: list[RetrievedChunk],
        seen: set[object],
        numbers: dict[object, int],
    ) -> tuple[str, list[RetrievedChunk], str, str, list[int]]:
        if call.name != SEARCH_TOOL.name:
            return "", [], f"Unknown tool: {call.name}", f"Unknown tool {call.name}", []
        raw_query = call.arguments.get("query") if isinstance(call.arguments, dict) else None
        query = str(raw_query).strip() if raw_query else question.strip()
        with tracer.start_as_current_span("agent.tool.search_documents") as span:
            span.set_attribute("tool.query.length", len(query))
            found = await self._retrieval.search(query)
            span.set_attribute("tool.hits", len(found))
        indexes: list[int] = []
        for chunk in found:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                citations.append(chunk)
                numbers[chunk.chunk_id] = len(citations)
            indexes.append(numbers[chunk.chunk_id])
        return query, found, format_passages(found, numbers), _summary(found), indexes


def format_passages(chunks: list[RetrievedChunk], numbers: dict[object, int]) -> str:
    if not chunks:
        return "No matching passages."
    blocks: list[str] = []
    for chunk in chunks:
        number = numbers[chunk.chunk_id]
        heading = f", heading: {chunk.heading}" if chunk.heading else ""
        blocks.append(f"[{number}] (document: {chunk.document_title}{heading})\n{chunk.content.strip()}")
    return "\n\n".join(blocks)


def _summary(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No matching passages."
    titles: list[str] = []
    for chunk in chunks:
        if chunk.document_title not in titles:
            titles.append(chunk.document_title)
    label = "passage" if len(chunks) == 1 else "passages"
    return f"{len(chunks)} {label} · {', '.join(titles)}"


def _initial_messages(question: str, history: list[tuple[str, str]]) -> list[ChatMessage]:
    messages: list[ChatMessage] = [ChatMessage(role="system", content=SYSTEM_PROMPT)]
    for role, content in history[-8:]:
        if role == "user" and content.strip():
            messages.append(ChatMessage(role="user", content=content))
        elif role == "assistant" and content.strip():
            messages.append(ChatMessage(role="assistant", content=content))
    messages.append(ChatMessage(role="user", content=question))
    return messages


async def _words(text: str) -> AsyncIterator[str]:
    parts = _WORD.findall(text)
    if not parts and text:
        yield text
        return
    for part in parts:
        yield part
