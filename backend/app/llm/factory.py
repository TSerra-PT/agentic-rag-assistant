from app.config import Settings, get_settings
from app.llm.bedrock import BedrockChat, BedrockEmbeddings
from app.llm.fake import FakeChatModel, FakeEmbeddings
from app.llm.openai_compatible import OpenAICompatibleChat, OpenAICompatibleEmbeddings
from app.llm.types import ChatModel, EmbeddingModel, LLMError

_chat: ChatModel | None = None
_embeddings: EmbeddingModel | None = None


def build_chat_model(settings: Settings) -> ChatModel:
    if settings.llm_provider == "fake":
        return FakeChatModel()
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise LLMError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAICompatibleChat(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_chat_model,
        )
    if settings.llm_provider == "bedrock":
        return BedrockChat(region=settings.bedrock_region, model_id=settings.bedrock_chat_model)
    raise LLMError(f"Unknown LLM provider: {settings.llm_provider}")


def build_embeddings(settings: Settings) -> EmbeddingModel:
    if settings.embedding_provider == "fake":
        return FakeEmbeddings(settings.embedding_dimensions)
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise LLMError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        return OpenAICompatibleEmbeddings(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_embedding_model,
            dimensions=settings.embedding_dimensions,
        )
    if settings.embedding_provider == "bedrock":
        return BedrockEmbeddings(
            region=settings.bedrock_region,
            model_id=settings.bedrock_embedding_model,
            dimensions=settings.embedding_dimensions,
        )
    raise LLMError(f"Unknown embedding provider: {settings.embedding_provider}")


def get_chat_model() -> ChatModel:
    global _chat
    if _chat is None:
        _chat = build_chat_model(get_settings())
    return _chat


def get_embeddings() -> EmbeddingModel:
    global _embeddings
    if _embeddings is None:
        _embeddings = build_embeddings(get_settings())
    return _embeddings


async def aclose_providers() -> None:
    global _chat, _embeddings
    if _chat is not None:
        await _chat.aclose()
    if _embeddings is not None:
        await _embeddings.aclose()
    _chat = None
    _embeddings = None


def reset_providers() -> None:
    global _chat, _embeddings
    _chat = None
    _embeddings = None
