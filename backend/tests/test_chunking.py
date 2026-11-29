from app.services.chunking import chunk_text


def test_markdown_headings_are_attached_to_chunks() -> None:
    text = (
        "# Harbor Search API\n\n"
        "## Rate limits\n\n"
        "The Harbor search API rate limit is 60 requests per minute per API key, "
        "with a burst of 10.\n"
    )
    chunks = chunk_text(text, size=800, overlap=120)
    assert len(chunks) == 1
    assert chunks[0].heading == "Rate limits"
    assert "60 requests per minute" in chunks[0].content


def test_long_paragraph_overlaps() -> None:
    paragraph = "alpha " * 400
    chunks = chunk_text(paragraph, size=500, overlap=80)
    assert len(chunks) >= 2
    assert chunks[0].content[-60:] in chunks[1].content


def test_short_note_stays_one_chunk() -> None:
    text = "On 12 March the indexer fell behind because a retry loop on malformed PDFs held one worker."
    chunks = chunk_text(text, size=800, overlap=120)
    assert len(chunks) == 1
    assert chunks[0].heading is None
