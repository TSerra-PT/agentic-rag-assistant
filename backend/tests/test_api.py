import json

import pytest
from httpx import AsyncClient

from app.main import app


def test_openapi_documents_the_stream_payload() -> None:
    schema = app.openapi()
    assert "/api/health" in schema["paths"]
    assert "/api/documents" in schema["paths"]
    assert "/api/documents/samples" in schema["paths"]
    assert "/api/chat" in schema["paths"]
    assert "/api/conversations" in schema["paths"]
    assert "ChatStreamEvent" in schema["components"]["schemas"]
    assert "text/event-stream" in schema["paths"]["/api/chat"]["post"]["responses"]["200"]["content"]


@pytest.mark.asyncio
async def test_health(client: AsyncClient) -> None:
    response = await client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "fake"
    assert body["embedding_dimensions"] == 384


@pytest.mark.asyncio
async def test_upload_chat_and_repeat_upload(client: AsyncClient) -> None:
    content = (
        b"# Harbor Search API\n\n"
        b"## Rate limits\n\n"
        b"The Harbor search API rate limit is 60 requests per minute per API key, "
        b"with a burst of 10.\n"
    )
    first = await client.post(
        "/api/documents",
        files={"file": ("harbor-search-api.md", content, "text/markdown")},
    )
    assert first.status_code == 201
    created = first.json()
    assert created["chunk_count"] >= 1
    assert created["title"] == "Harbor Search API"

    second = await client.post(
        "/api/documents",
        files={"file": ("harbor-search-api.md", content, "text/markdown")},
    )
    assert second.status_code == 200
    assert second.json()["id"] == created["id"]
    listed = await client.get("/api/documents")
    assert len(listed.json()) == 1

    chat = await client.post(
        "/api/chat",
        json={"message": "What is the rate limit on the Harbor search API?"},
    )
    assert chat.status_code == 200
    assert "text/event-stream" in chat.headers["content-type"]
    body = chat.text
    assert "event: tool_call" in body
    assert "event: tool_result" in body
    assert "60 requests per minute" in body
    assert "event: done" in body

    done = _done_payload(body)
    assert done["citations"]
    assert done["citations"][0]["filename"] == "harbor-search-api.md"
    assert done["agent_steps"][0]["kind"] == "tool_call"

    stored = await client.get(f"/api/conversations/{done['conversation_id']}")
    assert stored.status_code == 200
    messages = stored.json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert "60 requests per minute" in messages[1]["content"]

    follow = await client.post(
        "/api/chat",
        json={"message": "Hello, what can you do?", "conversation_id": done["conversation_id"]},
    )
    assert follow.status_code == 200
    assert "event: tool_call" not in follow.text
    assert "documents" in follow.text.lower()


@pytest.mark.asyncio
async def test_rejects_unknown_types_and_missing_conversation(client: AsyncClient) -> None:
    rejected = await client.post(
        "/api/documents",
        files={"file": ("notes.exe", b"not a document", "application/octet-stream")},
    )
    assert rejected.status_code == 415
    missing = await client.post(
        "/api/chat",
        json={
            "message": "Hello",
            "conversation_id": "00000000-0000-0000-0000-000000000000",
        },
    )
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_delete_document(client: AsyncClient) -> None:
    uploaded = await client.post(
        "/api/documents",
        files={"file": ("note.txt", b"A short note about the indexer queue depth and retries.\n", "text/plain")},
    )
    document_id = uploaded.json()["id"]
    deleted = await client.delete(f"/api/documents/{document_id}")
    assert deleted.status_code == 204
    assert (await client.get("/api/documents")).json() == []
    missing = await client.get(f"/api/documents/{document_id}")
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_sample_library(client: AsyncClient) -> None:
    response = await client.post("/api/documents/samples")
    assert response.status_code == 200
    names = {document["filename"] for document in response.json()["documents"]}
    assert names == {
        "harbor-search-api.md",
        "indexing-guidelines.md",
        "incident-note.txt",
        "collection-policy.pdf",
    }
    again = await client.post("/api/documents/samples")
    assert {document["id"] for document in again.json()["documents"]} == {
        document["id"] for document in response.json()["documents"]
    }


def _done_payload(body: str) -> dict[str, object]:
    for block in body.split("\n\n"):
        if "event: done" not in block:
            continue
        for line in block.splitlines():
            if line.startswith("data:"):
                payload = json.loads(line.removeprefix("data:"))
                assert isinstance(payload, dict)
                return payload
    raise AssertionError("done event missing")
