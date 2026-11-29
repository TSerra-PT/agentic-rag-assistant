from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db import get_session
from app.llm.factory import get_chat_model, get_embeddings
from app.services.chat import ChatService
from app.services.ingestion import IngestionService


def settings_dep() -> Settings:
    return get_settings()


def ingestion_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> IngestionService:
    return IngestionService(session, get_embeddings(), settings)


def chat_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> ChatService:
    return ChatService(session, get_chat_model(), get_embeddings(), settings)
