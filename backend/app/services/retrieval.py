import uuid
from dataclasses import dataclass
from typing import Any, cast

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.llm.types import EmbeddingModel
from app.models import Chunk, Document
from app.telemetry import get_tracer

log = structlog.get_logger(__name__)
tracer = get_tracer("agentic_rag.retrieval")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    filename: str
    heading: str | None
    content: str
    score: float


class RetrievalService:
    def __init__(self, session: AsyncSession, embeddings: EmbeddingModel, settings: Settings) -> None:
        self._session = session
        self._embeddings = embeddings
        self._settings = settings

    async def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        limit = k or self._settings.retrieval_top_k
        with tracer.start_as_current_span("retrieval.search") as span:
            span.set_attribute("retrieval.k", limit)
            vector = (await self._embeddings.embed([query]))[0]
            distance = cast(Any, Chunk.embedding).cosine_distance(vector)
            stmt = (
                select(Chunk, Document, distance.label("distance"))
                .join(Document, Document.id == Chunk.document_id)
                .where(Document.status == "ready")
                .order_by(distance)
                .limit(limit)
            )
            rows = (await self._session.execute(stmt)).all()
            found: list[RetrievedChunk] = []
            for chunk, document, raw_distance in rows:
                score = max(0.0, min(1.0, 1.0 - float(raw_distance)))
                found.append(
                    RetrievedChunk(
                        chunk_id=chunk.id,
                        document_id=document.id,
                        document_title=document.title,
                        filename=document.filename,
                        heading=chunk.heading,
                        content=chunk.content,
                        score=round(score, 4),
                    )
                )
            span.set_attribute("retrieval.hits", len(found))
            log.info(
                "retrieval",
                hits=len(found),
                top_score=found[0].score if found else None,
            )
            return found
