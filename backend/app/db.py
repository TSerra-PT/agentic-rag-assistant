from collections.abc import AsyncIterator

from pgvector.asyncpg import register_vector
from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


class Base(DeclarativeBase):
    pass


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)

        @event.listens_for(engine.sync_engine, "connect")
        def _register_vector(dbapi_connection: object, _connection_record: object) -> None:
            # asyncpg needs the vector type registered on each new connection.
            run_async = getattr(dbapi_connection, "run_async", None)
            if run_async is None:
                raise RuntimeError("asyncpg connection does not support run_async")
            run_async(register_vector)

        _engine = engine
    return _engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _sessionmaker


async def get_session() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


def reset_engine() -> None:
    """Drop cached engine state. Tests use this after building the schema on another loop."""

    global _engine, _sessionmaker
    _engine = None
    _sessionmaker = None


async def dispose_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _sessionmaker = None
