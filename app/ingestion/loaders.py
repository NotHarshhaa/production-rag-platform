"""Load raw document bytes into normalized text.

PDF is handled with PyMuPDF (page-aware); plain text and Markdown are decoded
as UTF-8 with a single synthetic page. Other file types are rejected early so
unsupported uploads never enter the pipeline.
"""

import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from html.parser import HTMLParser

from app.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".csv": "text/csv",
    ".html": "text/html",
    ".htm": "text/html",
    ".json": "application/json",
}


class UnsupportedFileTypeError(ValueError):
    """Raised when a document has an extension we cannot process."""


@dataclass
class LoadedDocument:
    name: str
    content_type: str
    text: str
    pages: list[str] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


def detect_content_type(filename: str) -> str:
    """Map a filename to its supported content type, or raise."""

    name = (filename or "").strip().lower()
    for extension, content_type in SUPPORTED_EXTENSIONS.items():
        if name.endswith(extension):
            return content_type
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise UnsupportedFileTypeError(
        f"Unsupported file type for {filename!r}. Supported types: {supported}"
    )


def load_document(filename: str, data: bytes) -> LoadedDocument:
    """Extract text from raw document bytes, preserving page boundaries."""

    content_type = detect_content_type(filename)
    if content_type == "application/pdf":
        return _load_pdf(filename, data)
    if content_type == "text/html":
        return _load_html(filename, data)
    if content_type == "text/csv":
        return _load_csv(filename, data)
    if content_type == "application/json":
        return _load_json(filename, data)
    return _load_text(filename, content_type, data)


def _load_pdf(filename: str, data: bytes) -> LoadedDocument:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - pymupdf is a core dependency
        raise RuntimeError(
            "PDF support requires PyMuPDF. Install it with: pip install pymupdf"
        ) from exc

    pages: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            pages.append(page.get_text("text"))

    text = "\n\n".join(page for page in pages if page.strip())
    logger.info("Loaded PDF document", extra={"file": filename, "pages": len(pages)})
    return LoadedDocument(
        name=filename,
        content_type="application/pdf",
        text=text,
        pages=pages,
    )


def _load_text(filename: str, content_type: str, data: bytes) -> LoadedDocument:
    text = data.decode("utf-8", errors="replace")
    return LoadedDocument(
        name=filename,
        content_type=content_type,
        text=text,
        pages=[text],
    )


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip += 1
        elif tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data.strip():
            self._parts.append(data.strip() + " ")

    def get_text(self) -> str:
        lines = [line.strip() for line in "".join(self._parts).splitlines()]
        return "\n".join(line for line in lines if line)


def _load_html(filename: str, data: bytes) -> LoadedDocument:
    raw = data.decode("utf-8", errors="replace")
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    text = parser.get_text()
    return LoadedDocument(name=filename, content_type="text/html", text=text, pages=[text])


def _load_csv(filename: str, data: bytes) -> LoadedDocument:
    raw = data.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(raw))
    rows = [" | ".join(cell.strip() for cell in row if cell.strip()) for row in reader]
    text = "\n".join(row for row in rows if row)
    return LoadedDocument(name=filename, content_type="text/csv", text=text, pages=[text])


def _load_json(filename: str, data: bytes) -> LoadedDocument:
    raw = data.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
        text = json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        text = raw
    return LoadedDocument(
        name=filename, content_type="application/json", text=text, pages=[text]
    )
