from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from app.services.errors import EmptyDocument, UnsupportedDocument

ALLOWED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}
MAX_EXTRACTED_CHARS = 200_000


def ensure_supported(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        label = suffix or "unknown"
        raise UnsupportedDocument(f"Unsupported file type '{label}'. Upload a PDF, Markdown, or plain text file.")
    return suffix


def extract_text(filename: str, data: bytes) -> str:
    suffix = ensure_supported(filename)
    text = _pdf_text(data) if suffix == ".pdf" else data.decode("utf-8", errors="replace")
    text = text.replace("\x00", "").strip()
    if not text:
        raise EmptyDocument("No text could be extracted from that file.")
    if len(text) > MAX_EXTRACTED_CHARS:
        text = text[:MAX_EXTRACTED_CHARS]
    return text


def infer_title(filename: str, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            return stripped[2:].strip()[:512]
        if len(stripped) <= 80:
            return stripped[:512]
        break
    return Path(filename).stem.replace("-", " ").replace("_", " ")[:512]


def _pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as exc:
        raise UnsupportedDocument("That PDF could not be read.") from exc
    if reader.is_encrypted:
        raise UnsupportedDocument("Encrypted PDFs are not supported.")
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)
