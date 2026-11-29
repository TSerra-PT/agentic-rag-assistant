import os
from collections.abc import AsyncIterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["LLM_PROVIDER"] = "fake"
os.environ["EMBEDDING_PROVIDER"] = "fake"
os.environ["EMBEDDING_DIMENSIONS"] = "384"
os.environ["DISABLE_STREAM_PACE"] = "true"
os.environ["LOG_JSON"] = "false"
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["SAMPLE_DOCS_DIR"] = str(ROOT / "docs" / "sample")
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://rag:rag@localhost:5432/rag",
)

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.config import get_settings
from app.db import Base, get_engine, get_sessionmaker
from app.main import app

get_settings.cache_clear()


@pytest.fixture(scope="session")
async def database() -> AsyncIterator[None]:
    import app.models  # noqa: F401

    engine = get_engine()
    async with engine.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.run_sync(Base.metadata.drop_all)
        await connection.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


@pytest.fixture
async def client(database: None) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http
    async with get_engine().begin() as connection:
        await connection.execute(text("TRUNCATE messages, conversations, chunks, documents RESTART IDENTITY CASCADE"))


@pytest.fixture
async def db_session(database: None):
    factory = get_sessionmaker()
    async with factory() as session:
        yield session
        await session.rollback()
