"""Text extraction for PDF, DOCX, TXT and Markdown files. No OCR.

A scanned PDF has no text layer and extracts to nothing; the ingest layer reports that
as :class:`~fifty_rag.errors.EmptyDocumentError`.
"""

from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path
from typing import Final

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from fifty_rag.errors import ExtractionError
from fifty_rag.ingest.models import Ext, PageText

SUFFIXES: Final[dict[str, Ext]] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}
"""Supported file suffixes and the format each one is read as."""

# Word splits one word across runs, so plain tags are removed without a gap. Paragraph
# ends and breaks become newlines, which the chunker uses to find headings.
_DOCX_NEWLINE_RE = re.compile(r"</w:p>|<w:(?:br|cr)\b[^>]*>")
_DOCX_TAB_RE = re.compile(r"<w:tab\b[^>]*/>")
# Field codes (e.g. a table of contents) and deleted tracked text are not visible text.
_DOCX_HIDDEN_RE = re.compile(r"<w:(instrText|delText)\b[^>]*>.*?</w:\1>", re.DOTALL)
_XML_TAG_RE = re.compile(r"<[^>]+>")


def format_of(path: Path) -> Ext:
    """Return the format ``path`` is read as.

    Raises:
        ExtractionError: If the suffix is not in :data:`SUFFIXES`.
    """
    ext = SUFFIXES.get(path.suffix.lower())
    if ext is None:
        raise ExtractionError(
            f"unsupported format for extraction: {path.name!r}",
            context={"file": path.name, "suffix": path.suffix.lower()},
        )
    return ext


def extract_pdf_pages(path: Path) -> list[str]:
    """Return the raw text layer of every page, in order. A page without text is ``""``.

    Raises:
        ExtractionError: If the file is unreadable or not a PDF.
    """
    try:
        reader = PdfReader(str(path))
        return [page.extract_text() or "" for page in reader.pages]
    except (PyPdfError, OSError, ValueError, KeyError) as exc:
        raise ExtractionError(
            f"cannot read PDF {path.name!r}: {exc}",
            context={"file": path.name},
        ) from exc


def extract_docx_text(path: Path) -> str:
    """Return the raw body text of a DOCX file, one line per paragraph.

    Raises:
        ExtractionError: If the archive is corrupt or has no body.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            raw = archive.read("word/document.xml").decode("utf-8", "replace")
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ExtractionError(
            f"cannot read DOCX {path.name!r}: {exc}",
            context={"file": path.name},
        ) from exc
    raw = _DOCX_HIDDEN_RE.sub("", raw)
    raw = _DOCX_NEWLINE_RE.sub("\n", raw)
    raw = _DOCX_TAB_RE.sub(" ", raw)
    return html.unescape(_XML_TAG_RE.sub("", raw))


def extract_plain_text(path: Path) -> str:
    """Return the contents of a UTF-8 text file (a byte-order mark is dropped).

    Raises:
        ExtractionError: If the file is unreadable or not UTF-8.
    """
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExtractionError(
            f"cannot read text file {path.name!r}: {exc}",
            context={"file": path.name},
        ) from exc


def extract_pages(path: Path) -> list[PageText]:
    """Extract raw page texts, choosing the reader by file suffix.

    Raises:
        ExtractionError: If the file is unreadable or of an unsupported type.
    """
    ext = format_of(path)
    if ext == "pdf":
        return [PageText(index=i, text=t) for i, t in enumerate(extract_pdf_pages(path))]
    text = extract_docx_text(path) if ext == "docx" else extract_plain_text(path)
    return [PageText(index=0, text=text)]


__all__ = [
    "SUFFIXES",
    "extract_docx_text",
    "extract_pages",
    "extract_pdf_pages",
    "extract_plain_text",
    "format_of",
]
