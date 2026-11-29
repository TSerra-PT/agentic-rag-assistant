import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class TextChunk:
    content: str
    heading: str | None
    position: int


def chunk_text(text: str, size: int, overlap: int) -> list[TextChunk]:
    """Split a document on Markdown headings, then pack paragraphs into windows.

    Overlap keeps a short tail of the previous window so a fact that sits on a
    boundary is still retrieved with either neighbour.
    """

    if size < 100:
        raise ValueError("chunk size must be at least 100 characters")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk overlap must be smaller than the chunk size")

    chunks: list[TextChunk] = []
    for heading, body in _sections(text):
        for piece in _windows(body, size, overlap):
            content = piece.strip()
            if len(content) < 40:
                continue
            chunks.append(TextChunk(content=content, heading=heading, position=len(chunks)))
    if not chunks and text.strip():
        chunks.append(TextChunk(content=text.strip()[:size], heading=None, position=0))
    return chunks


def _sections(text: str) -> list[tuple[str | None, str]]:
    heading: str | None = None
    buffer: list[str] = []
    sections: list[tuple[str | None, str]] = []
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((heading, body))
            heading = match.group(2).strip()[:512]
            buffer = []
            continue
        buffer.append(line)
    body = "\n".join(buffer).strip()
    if body:
        sections.append((heading, body))
    if not sections and text.strip():
        return [(None, text.strip())]
    return sections


def _windows(text: str, size: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        return []
    windows: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            windows.append("\n\n".join(current))

    for paragraph in paragraphs:
        if len(paragraph) > size:
            flush()
            current = []
            start = 0
            while start < len(paragraph):
                end = min(start + size, len(paragraph))
                windows.append(paragraph[start:end])
                if end == len(paragraph):
                    break
                start = max(end - overlap, start + 1)
            continue
        candidate = "\n\n".join([*current, paragraph])
        if current and len(candidate) > size:
            flush()
            tail = current[-1]
            current = [tail] if len(tail) <= overlap else []
        current.append(paragraph)
    flush()
    return windows
