from fastapi import APIRouter

from app.api.routes import chat, documents, health

router = APIRouter()
router.include_router(health.router, tags=["health"])
router.include_router(documents.router, prefix="/documents", tags=["documents"])
router.include_router(chat.router, tags=["chat"])
