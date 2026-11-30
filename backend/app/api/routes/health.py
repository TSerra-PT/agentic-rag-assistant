from fastapi import APIRouter, Depends

from app.api.deps import settings_dep
from app.config import Settings
from app.schemas import HealthOut

router = APIRouter()


@router.get("/health", response_model=HealthOut)
async def health(settings: Settings = Depends(settings_dep)) -> HealthOut:
    return HealthOut(
        status="ok",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        embedding_dimensions=settings.embedding_dimensions,
    )
