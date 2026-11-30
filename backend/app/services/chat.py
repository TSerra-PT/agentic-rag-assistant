import asyncio
import uuid
from collections.abc import AsyncIterator

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.llm.types import ChatModel, EmbeddingModel
from app.models import Conversation
from app.repositories.conversations import ConversationRepository
from app.schemas import AgentStepOut, ChatStreamEvent, CitationOut
from app.services.agent import Agent
from app.services.errors import NotFoundError
from app.services.retrieval import RetrievalService, RetrievedChunk

log = structlog.get_logger(__name__)


class ChatService:
    def __init__(
        self,
        session: AsyncSession,
        chat: ChatModel,
        embeddings: EmbeddingModel,
        settings: Settings,
    ) -> None:
        self._session = session
        self._chat = chat
        self._embeddings = embeddings
        self._settings = settings
        self._conversations = ConversationRepository(session)

    async def stream(
        self,
        *,
        message: str,
        conversation_id: uuid.UUID | None,
    ) -> AsyncIterator[ChatStreamEvent]:
        history: list[tuple[str, str]]
        if conversation_id is None:
            conversation = self._new_conversation(message)
            await self._session.flush()
            history = []
        else:
            loaded = await self._conversations.get(conversation_id)
            if loaded is None:
                raise NotFoundError("Conversation not found.")
            conversation = loaded
            prior = await self._conversations.recent_messages(conversation.id)
            history = [(item.role, item.content) for item in prior]

        self._conversations.add_message(
            conversation_id=conversation.id,
            role="user",
            content=message,
        )
        await self._session.flush()

        agent = Agent(
            chat=self._chat,
            retrieval=RetrievalService(self._session, self._embeddings, self._settings),
            settings=self._settings,
        )
        steps: list[AgentStepOut] = []
        citations: list[RetrievedChunk] = []
        answer_parts: list[str] = []
        pace = self._settings.llm_provider == "fake" and not self._settings.disable_stream_pace

        async for event in agent.run(message, history):
            if event.type == "tool_call":
                step = AgentStepOut(
                    kind="tool_call",
                    tool_name=event.tool_name or "search_documents",
                    arguments=dict(event.arguments or {}),
                )
                steps.append(step)
                yield ChatStreamEvent(
                    type="tool_call",
                    tool_name=step.tool_name,
                    arguments=step.arguments,
                )
            elif event.type == "tool_result":
                step = AgentStepOut(
                    kind="tool_result",
                    tool_name=event.tool_name or "search_documents",
                    summary=event.summary,
                    chunk_indexes=list(event.chunk_indexes or []),
                )
                steps.append(step)
                yield ChatStreamEvent(
                    type="tool_result",
                    tool_name=step.tool_name,
                    summary=step.summary,
                    chunk_indexes=step.chunk_indexes,
                )
            elif event.type == "token" and event.text:
                answer_parts.append(event.text)
                yield ChatStreamEvent(type="token", text=event.text)
                if pace:
                    await asyncio.sleep(0.012)
            elif event.type == "done":
                citations = list(event.citations or [])

        answer = "".join(answer_parts).strip()
        citation_models = [_citation_out(chunk, index) for index, chunk in enumerate(citations, start=1)]
        assistant = self._conversations.add_message(
            conversation_id=conversation.id,
            role="assistant",
            content=answer,
            citations=[item.model_dump(mode="json") for item in citation_models],
            agent_steps=[item.model_dump(mode="json") for item in steps],
        )
        await self._session.commit()
        log.info(
            "chat_completed",
            conversation_id=str(conversation.id),
            steps=len(steps),
            citations=len(citation_models),
        )
        yield ChatStreamEvent(
            type="done",
            conversation_id=conversation.id,
            message_id=assistant.id,
            answer=answer,
            citations=citation_models,
            agent_steps=steps,
        )

    def _new_conversation(self, message: str) -> Conversation:
        title = " ".join(message.split())[:80] or "New conversation"
        conversation = Conversation(id=uuid.uuid4(), title=title)
        self._conversations.add(conversation)
        return conversation


def _citation_out(chunk: RetrievedChunk, index: int) -> CitationOut:
    return CitationOut(
        index=index,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_title=chunk.document_title,
        filename=chunk.filename,
        heading=chunk.heading,
        content=chunk.content,
        score=chunk.score,
    )
