"""Read a file's text: picks the reader by suffix, and uses OCR where there is no text.

OCR runs on your own machine with Tesseract unless you pass another engine.
"""

from __future__ import annotations

import html
import logging
import re
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from fifty_rag.errors import ExtractionError
from fifty_rag.ingest.formats import READERS, Extracted, decode
from fifty_rag.ingest.models import PageText
from fifty_rag.ingest.ocr import DEFAULT_OCR, OCR, render_pdf_pages

_log: Final = logging.getLogger(__name__)

SUFFIXES: Final[dict[str, str]] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
    ".odt": "odt",
    ".epub": "epub",
    ".html": "html",
    ".htm": "html",
    ".xhtml": "html",
    ".eml": "eml",
    ".csv": "csv",
    ".tsv": "csv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".txt": "txt",
    ".text": "txt",
    ".rst": "txt",
    ".md": "md",
    ".markdown": "md",
}
"""Supported file suffixes and the format each one is read as."""

IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)
"""Image suffixes, read with OCR."""

Loader = Callable[[Path], str]
"""Your own reader for a file type: a path in, Markdown or plain text out."""

# Word splits one word across runs, so plain tags are removed without a gap. Paragraph
# ends and breaks become newlines, which the chunker uses to find headings.
_DOCX_NEWLINE_RE = re.compile(r"</w:p>|<w:(?:br|cr)\b[^>]*>")
_DOCX_TAB_RE = re.compile(r"<w:tab\b[^>]*/>")
# Field codes (e.g. a table of contents) and deleted tracked text are not visible text.
_DOCX_HIDDEN_RE = re.compile(r"<w:(instrText|delText)\b[^>]*>.*?</w:\1>", re.DOTALL)
_DOCX_STYLE_RE = re.compile(r'<w:pStyle\b[^>]*?w:val="([^"]*)"[^>]*>')
_DOCX_STYLE_DEF_RE = re.compile(r'<w:style\b[^>]*?w:styleId="([^"]*)".*?</w:style>', re.DOTALL)
_DOCX_HEADING_NAME_RE = re.compile(r'<w:name w:val="(?:heading ([1-9])|(title))"', re.IGNORECASE)
_XML_TAG_RE = re.compile(r"<[^>]+>")


def format_of(path: Path) -> str:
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

    Paragraphs in a heading style start with ``#``.

    Raises:
        ExtractionError: If the archive is corrupt or has no body.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            raw = archive.read("word/document.xml").decode("utf-8", "replace")
            styles = ""
            if "word/styles.xml" in archive.namelist():
                styles = archive.read("word/styles.xml").decode("utf-8", "replace")
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ExtractionError(
            f"cannot read DOCX {path.name!r}: {exc}",
            context={"file": path.name},
        ) from exc
    # Style ids are translated in some languages of Word; the names in styles.xml are not.
    levels = {
        style[1]: int(name[1] or 1)
        for style in _DOCX_STYLE_DEF_RE.finditer(styles)
        if (name := _DOCX_HEADING_NAME_RE.search(style[0]))
    }
    raw = _DOCX_STYLE_RE.sub(
        lambda m: "#" * min(levels[m[1]], 6) + " " if m[1] in levels else "", raw
    )
    raw = _DOCX_HIDDEN_RE.sub("", raw)
    raw = _DOCX_NEWLINE_RE.sub("\n", raw)
    raw = _DOCX_TAB_RE.sub(" ", raw)
    return html.unescape(_XML_TAG_RE.sub("", raw))


def extract_plain_text(path: Path) -> str:
    """Return the contents of a UTF-8 or UTF-16 text file (a byte-order mark is dropped).

    Raises:
        ExtractionError: If the file is unreadable or not UTF-8.
    """
    try:
        return decode(path.read_bytes(), path.name)
    except OSError as exc:
        raise ExtractionError(
            f"cannot read text file {path.name!r}: {exc}",
            context={"file": path.name},
        ) from exc


def extract(
    path: Path, *, ocr: OCR | None = DEFAULT_OCR, loaders: Mapping[str, Loader] | None = None
) -> Extracted:
    """Read a file with the reader for its suffix. ``loaders`` come before built-in readers.

    PDF pages without text go to ``ocr``. If Tesseract is only the default and is not
    installed, a PDF with some text is read without those pages, with a logged warning.

    Raises:
        ExtractionError: If the file is unreadable or of an unsupported type.
    """
    suffix = path.suffix.lower()
    try:
        if loaders and suffix in loaders:
            return Extracted([loaders[suffix](path)], markdown=True)
        if ocr is not None and suffix in IMAGE_SUFFIXES:
            return Extracted([ocr(path.read_bytes())], markdown=getattr(ocr, "markdown", False))
        ext = format_of(path)
        if ext in READERS:
            return READERS[ext](path)
        if ext == "pdf":
            pages = extract_pdf_pages(path)
            blank = [i for i, text in enumerate(pages) if not text.strip()]
            if ocr is None or not blank:
                return Extracted(pages)
            all_scanned = len(blank) == len(pages)
            if ocr is DEFAULT_OCR and not DEFAULT_OCR.available and not all_scanned:
                _log.warning(
                    "%s: %s of %s pages have no text and were left out. If they are scans, "
                    "install Tesseract or pass ocr=.",
                    path.name,
                    len(blank),
                    len(pages),
                )
                return Extracted(pages)
            images = render_pdf_pages(path, blank, dpi=getattr(ocr, "dpi", 300))
            for i, image in zip(blank, images, strict=True):
                pages[i] = ocr(image)
            unread = [i + 1 for i in blank if not pages[i].strip()]
            if unread:
                _log.warning(
                    "%s: no text was found on scanned pages %s. They are blank, or too poor for "
                    "this reader.",
                    path.name,
                    unread,
                )
            return Extracted(pages, markdown=all_scanned and getattr(ocr, "markdown", False))
        if ext == "docx":
            text = extract_docx_text(path)
            return Extracted([text], markdown=re.search(r"^#{1,6} \S", text, re.M) is not None)
        return Extracted([extract_plain_text(path)], markdown=ext == "md")
    except ExtractionError:
        raise
    except Exception as exc:  # parsers raise many unrelated types on a damaged file
        raise ExtractionError(
            f"cannot read {path.name!r}: {type(exc).__name__}: {exc}",
            context={"file": path.name, "wrapped": type(exc).__name__},
        ) from exc


def extract_pages(path: Path) -> list[PageText]:
    """Return only the page texts of :func:`extract`."""
    return [PageText(index=i, text=text) for i, text in enumerate(extract(path).pages)]


__all__ = [
    "IMAGE_SUFFIXES",
    "SUFFIXES",
    "Loader",
    "extract",
    "extract_docx_text",
    "extract_pages",
    "extract_pdf_pages",
    "extract_plain_text",
    "format_of",
]
