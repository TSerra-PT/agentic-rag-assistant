import json
from pathlib import Path

import pytest

from app.llm.fake import FakeEmbeddings
from app.services.chunking import chunk_text
from app.services.extract import extract_text

ROOT = Path(__file__).resolve().parents[2]
DATASET = json.loads((ROOT / "backend" / "evals" / "dataset.json").read_text(encoding="utf-8"))


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


@pytest.mark.asyncio
async def test_overlapping_wording_ranks_above_unrelated_text() -> None:
    embedder = FakeEmbeddings(384)
    vectors = await embedder.embed(
        [
            "The Harbor search API rate limit is 60 requests per minute per API key.",
            "rate limit requests per minute on the Harbor search API",
            "banana smoothie recipe with oats and cinnamon",
        ]
    )
    assert _cosine(vectors[0], vectors[1]) > _cosine(vectors[0], vectors[2])


@pytest.mark.asyncio
async def test_sample_questions_rank_the_expected_document_first() -> None:
    sample_dir = ROOT / "docs" / "sample"
    chunks: list[tuple[str, str]] = []
    for path in sorted(sample_dir.iterdir()):
        if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        text = extract_text(path.name, path.read_bytes())
        for piece in chunk_text(text, size=800, overlap=120):
            chunks.append((path.name, piece.content))
    assert chunks, "sample documents did not produce chunks"

    questions = [
        (case["question"], case["expected_documents"][0]) for case in DATASET["cases"] if case["expects_retrieval"]
    ]
    embedder = FakeEmbeddings(384)
    vectors = await embedder.embed([content for _, content in chunks] + [question for question, _ in questions])
    chunk_vectors = vectors[: len(chunks)]
    query_vectors = vectors[len(chunks) :]
    for (question, expected), query_vector in zip(questions, query_vectors, strict=True):
        ranked = sorted(
            zip(chunks, chunk_vectors, strict=True),
            key=lambda item: _cosine(query_vector, item[1]),
            reverse=True,
        )
        winner = ranked[0][0][0]
        assert winner == expected, f"{question} ranked {winner}, expected {expected}"
