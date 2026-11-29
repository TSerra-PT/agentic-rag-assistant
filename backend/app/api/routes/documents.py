import asyncio
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ingestion_service, settings_dep
from app.config import Settings
from app.db import get_session
from app.repositories.documents import DocumentRepository
from app.schemas import DocumentOut, SampleIngestOut
from app.services.errors import DocumentError, UnsupportedDocument
from app.services.ingestion import IngestionService

router = APIRouter()


@router.get("", response_model=list[DocumentOut])
async def list_documents(session: AsyncSession = Depends(get_session)) -> list[DocumentOut]:
    documents = await DocumentRepository(session).list_recent()
    return [DocumentOut.model_validate(document) for document in documents]


@router.post("/samples", response_model=SampleIngestOut)
async def ingest_samples(
    service: IngestionService = Depends(ingestion_service),
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> SampleIngestOut:
    try:
        files = await asyncio.to_thread(_load_samples, Path(settings.sample_docs_dir))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    indexed: list[DocumentOut] = []
    for filename, data in files:
        try:
            document, _created = await service.ingest_bytes(
                filename=filename,
                media_type=_media_type(filename),
                data=data,
            )
            await session.commit()
        except DocumentError as exc:
            await session.rollback()
            raise HTTPException(status_code=400, detail=f"{filename}: {exc}") from exc
        except IntegrityError:
            await session.rollback()
            existing = await DocumentRepository(session).get_by_sha(_sha(data))
            if existing is None:
                raise
            document = existing
        indexed.append(DocumentOut.model_validate(document))
    return SampleIngestOut(documents=indexed)


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
) -> DocumentOut:
    document = await DocumentRepository(session).get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DocumentOut.model_validate(document)


@router.post("", response_model=DocumentOut)
async def upload_document(
    file: UploadFile,
    response: Response,
    service: IngestionService = Depends(ingestion_service),
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> DocumentOut:
    filename = file.filename or "upload.txt"
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="File is empty.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File exceeds the 5 MB upload limit.")
    try:
        document, created = await service.ingest_bytes(
            filename=filename,
            media_type=file.content_type or _media_type(filename),
            data=data,
        )
        await session.commit()
    except UnsupportedDocument as exc:
        await session.rollback()
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except DocumentError as exc:
        await session.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IntegrityError:
        await session.rollback()
        existing = await DocumentRepository(session).get_by_sha(_sha(data))
        if existing is None:
            raise
        response.status_code = 200
        return DocumentOut.model_validate(existing)
    response.status_code = 201 if created else 200
    return DocumentOut.model_validate(document)


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: uuid.UUID,
    service: IngestionService = Depends(ingestion_service),
    session: AsyncSession = Depends(get_session),
) -> None:
    deleted = await service.delete(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    await session.commit()


def _load_samples(directory: Path) -> list[tuple[str, bytes]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Sample directory not found: {directory}")
    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}
    )
    if not files:
        raise FileNotFoundError("No sample documents are available.")
    return [(path.name, path.read_bytes()) for path in files]


def _media_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in {".md", ".markdown"}:
        return "text/markdown"
    return "text/plain"


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()
