import uuid

import pytest

from app.config import Settings
from app.llm.fake import DIRECT_REPLY, FakeChatModel
from app.services.agent import Agent
from app.services.retrieval import RetrievedChunk


class ScriptedRetrieval:
    def __init__(self, batches: list[list[RetrievedChunk]]) -> None:
        self._batches = list(batches)
        self.queries: list[str] = []

    async def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        self.queries.append(query)
        if not self._batches:
            return []
        return self._batches.pop(0)


def _chunk(content: str, filename: str = "harbor-search-api.md") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title="Harbor Search API",
        filename=filename,
        heading="Rate limits",
        content=content,
        score=0.8,
    )


def _settings() -> Settings:
    return Settings(
        llm_provider="fake",
        embedding_provider="fake",
        embedding_dimensions=384,
        disable_stream_pace=True,
    )


@pytest.mark.asyncio
async def test_greeting_does_not_retrieve() -> None:
    retrieval = ScriptedRetrieval([])
    agent = Agent(FakeChatModel(), retrieval, _settings())  # type: ignore[arg-type]
    events = [event async for event in agent.run("Hello, what can you do?", [])]
    assert not any(event.type == "tool_call" for event in events)
    answer = "".join(event.text or "" for event in events if event.type == "token")
    assert answer == DIRECT_REPLY
    assert retrieval.queries == []


@pytest.mark.asyncio
async def test_document_question_cites_the_passage() -> None:
    passage = "The Harbor search API rate limit is 60 requests per minute per API key, with a burst of 10."
    retrieval = ScriptedRetrieval([[_chunk(passage)]])
    agent = Agent(FakeChatModel(), retrieval, _settings())  # type: ignore[arg-type]
    events = [event async for event in agent.run("What is the rate limit on the Harbor search API?", [])]
    calls = [event for event in events if event.type == "tool_call"]
    results = [event for event in events if event.type == "tool_result"]
    answer = "".join(event.text or "" for event in events if event.type == "token")
    assert len(calls) == 1
    assert calls[0].arguments == {"query": "What is the rate limit on the Harbor search API?"}
    assert results[0].summary is not None and "Harbor Search API" in results[0].summary
    assert "60 requests per minute" in answer
    assert "[1]" in answer
    done = next(event for event in events if event.type == "done")
    assert done.citations and done.citations[0].filename == "harbor-search-api.md"


@pytest.mark.asyncio
async def test_empty_search_is_retried_once() -> None:
    passage = "Clients authenticate to the Harbor search API with a Bearer token issued by the Harbor console."
    retrieval = ScriptedRetrieval([[], [_chunk(passage, filename="harbor-search-api.md")]])
    agent = Agent(FakeChatModel(), retrieval, _settings())  # type: ignore[arg-type]
    events = [event async for event in agent.run("How does a client authenticate to the Harbor search API?", [])]
    calls = [event for event in events if event.type == "tool_call"]
    answer = "".join(event.text or "" for event in events if event.type == "token")
    assert len(calls) == 2
    assert calls[0].arguments != calls[1].arguments
    assert "Bearer" in answer
