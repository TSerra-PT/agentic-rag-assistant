from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    media_type: str
    title: str
    status: str
    error: str | None
    byte_size: int
    chunk_count: int
    created_at: datetime


class CitationOut(BaseModel):
    index: int
    chunk_id: UUID
    document_id: UUID
    document_title: str
    filename: str
    heading: str | None
    content: str
    score: float


class AgentStepOut(BaseModel):
    kind: Literal["tool_call", "tool_result"]
    tool_name: str
    arguments: dict[str, Any] | None = None
    summary: str | None = None
    chunk_indexes: list[int] = Field(default_factory=list)


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationOut]
    agent_steps: list[AgentStepOut]
    created_at: datetime


class ConversationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    created_at: datetime


class ConversationOut(ConversationSummary):
    messages: list[MessageOut]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: UUID | None = None


class HealthOut(BaseModel):
    status: Literal["ok"]
    llm_provider: str
    embedding_provider: str
    embedding_dimensions: int


class SampleIngestOut(BaseModel):
    documents: list[DocumentOut]


class ChatStreamEvent(BaseModel):
    """One SSE payload. The event name matches ``type``."""

    type: Literal["tool_call", "tool_result", "token", "done", "error"]
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    summary: str | None = None
    chunk_indexes: list[int] | None = None
    text: str | None = None
    conversation_id: UUID | None = None
    message_id: UUID | None = None
    answer: str | None = None
    citations: list[CitationOut] | None = None
    agent_steps: list[AgentStepOut] | None = None
    detail: str | None = None
