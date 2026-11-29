import json
import uuid
from collections.abc import AsyncIterator

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import chat_service
from app.db import get_session
from app.llm.types import LLMError
from app.repositories.conversations import ConversationRepository
from app.schemas import ChatRequest, ChatStreamEvent, ConversationOut, ConversationSummary, MessageOut
from app.services.chat import ChatService
from app.services.errors import NotFoundError

router = APIRouter()
log = structlog.get_logger(__name__)


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    session: AsyncSession = Depends(get_session),
) -> list[ConversationSummary]:
    rows = await ConversationRepository(session).list_recent()
    return [ConversationSummary.model_validate(row) for row in rows]


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
async def get_conversation(
    conversation_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
) -> ConversationOut:
    conversation = await ConversationRepository(session).get(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return ConversationOut(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        messages=[MessageOut.model_validate(message) for message in conversation.messages],
    )


@router.post("/chat")
async def chat(
    body: ChatRequest,
    service: ChatService = Depends(chat_service),
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    if body.conversation_id is not None:
        existing = await ConversationRepository(session).get(body.conversation_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    async def generate() -> AsyncIterator[str]:
        try:
            async for event in service.stream(
                message=body.message,
                conversation_id=body.conversation_id,
            ):
                yield _frame(event)
        except NotFoundError as exc:
            await session.rollback()
            yield _frame(ChatStreamEvent(type="error", detail=str(exc)))
        except LLMError as exc:
            await session.rollback()
            log.warning("chat_provider_error", detail=str(exc))
            yield _frame(ChatStreamEvent(type="error", detail=str(exc)))
        except Exception:
            await session.rollback()
            log.exception("chat_failed")
            yield _frame(ChatStreamEvent(type="error", detail="The assistant failed while answering."))

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _frame(event: ChatStreamEvent) -> str:
    payload = event.model_dump(mode="json", exclude_none=True)
    return f"event: {event.type}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
