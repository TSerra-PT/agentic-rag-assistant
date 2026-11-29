import asyncio
import hashlib
import uuid
from pathlib import Path

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.llm.types import EmbeddingModel
from app.models import Chunk, Document
from app.repositories.documents import DocumentRepository
from app.services.chunking import chunk_text
from app.services.errors import EmptyDocument
from app.services.extract import extract_text, infer_title
from app.telemetry import get_tracer

log = structlog.get_logger(__name__)
tracer = get_tracer("agentic_rag.ingestion")


class IngestionService:
    def __init__(self, session: AsyncSession, embeddings: EmbeddingModel, settings: Settings) -> None:
        self._session = session
        self._embeddings = embeddings
        self._settings = settings
        self._documents = DocumentRepository(session)

    async def ingest_bytes(
        self,
        *,
        filename: str,
        media_type: str,
        data: bytes,
    ) -> tuple[Document, bool]:
        """Index a file. Returns the document and whether it was newly created."""

        with tracer.start_as_current_span("ingestion.ingest") as span:
            span.set_attribute("ingestion.filename", filename)
            span.set_attribute("ingestion.bytes", len(data))
            sha = hashlib.sha256(data).hexdigest()
            existing = await self._documents.get_by_sha(sha)
            if existing is not None and existing.status == "ready":
                log.info("document_already_indexed", document_id=str(existing.id), filename=filename)
                return existing, False

            text = await asyncio.to_thread(extract_text, filename, data)
            pieces = await asyncio.to_thread(
                chunk_text,
                text,
                self._settings.chunk_size,
                self._settings.chunk_overlap,
            )
            if not pieces:
                raise EmptyDocument("No indexable text remained after chunking.")
            vectors = await self._embeddings.embed([piece.content for piece in pieces])
            if len(vectors) != len(pieces):
                raise RuntimeError("Embedding provider returned the wrong number of vectors")

            document = Document(
                filename=Path(filename).name[:512],
                media_type=(media_type or "application/octet-stream")[:128],
                title=infer_title(filename, text),
                sha256=sha,
                status="ready",
                byte_size=len(data),
                chunk_count=len(pieces),
            )
            self._documents.add(document)
            await self._session.flush()
            for piece, vector in zip(pieces, vectors, strict=True):
                self._session.add(
                    Chunk(
                        document_id=document.id,
                        position=piece.position,
                        content=piece.content,
                        heading=piece.heading,
                        embedding=vector,
                    )
                )
            log.info(
                "document_indexed",
                document_id=str(document.id),
                filename=document.filename,
                chunks=document.chunk_count,
            )
            return document, True

    async def delete(self, document_id: uuid.UUID) -> bool:
        document = await self._documents.get(document_id)
        if document is None:
            return False
        await self._documents.delete(document)
        return True
