import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from starlette.responses import Response

from app.api.routes import router as api_router
from app.config import get_settings
from app.db import dispose_engine
from app.llm.factory import aclose_providers, get_chat_model, get_embeddings
from app.log_setup import configure_logging
from app.schemas import ChatStreamEvent
from app.telemetry import setup_telemetry

log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    setup_telemetry(settings)
    # Build providers at startup so a missing API key fails before the first request.
    get_chat_model()
    get_embeddings()
    log.info(
        "startup",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        embedding_dimensions=settings.embedding_dimensions,
    )
    yield
    await aclose_providers()
    await dispose_engine()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Document Q&A. An agent decides whether to retrieve passages "
            "before it answers, and every answer can cite those passages."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def bind_request(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router, prefix="/api")
    _install_openapi(app)
    FastAPIInstrumentor.instrument_app(app)
    return app


def _install_openapi(app: FastAPI) -> None:
    def custom() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        extra = ChatStreamEvent.model_json_schema(ref_template="#/components/schemas/{model}")
        definitions = extra.pop("$defs", {})
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        for name, definition in definitions.items():
            components.setdefault(name, definition)
        components["ChatStreamEvent"] = extra
        chat_post = schema.get("paths", {}).get("/api/chat", {}).get("post")
        if isinstance(chat_post, dict):
            responses = chat_post.setdefault("responses", {})
            responses["200"] = {
                "description": (
                    "Server-Sent Events. Each data payload is a ChatStreamEvent. "
                    "The event name matches type: tool_call, tool_result, token, done, or error."
                ),
                "content": {"text/event-stream": {"schema": {"$ref": "#/components/schemas/ChatStreamEvent"}}},
            }
        app.openapi_schema = schema
        return schema

    app.openapi = custom  # type: ignore[method-assign]


app = create_app()
