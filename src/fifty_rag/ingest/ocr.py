"""Text recognition for scanned PDFs and images.

An OCR engine is any function from image bytes to text, so a cloud service or a vision model
fits as well as :class:`TesseractOCR`.
"""

from __future__ import annotations

import io
import subprocess
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from fifty_rag.errors import ExtractionError

OCR = Callable[[bytes], str]
"""Turns the bytes of an image file (PNG for PDF pages) into text."""

_pdfium_lock = threading.Lock()  # pdfium must not run in two threads at once


class TesseractOCR:
    """OCR with the free `Tesseract <https://tesseract-ocr.github.io>`_ program.

    Install the program itself, e.g. ``brew install tesseract`` or
    ``apt install tesseract-ocr``, plus the data for each language you need.

    Args:
        lang: Tesseract language codes, e.g. ``"eng"`` or ``"ara+eng"``.
        command: The program's name or path.
        timeout: Seconds allowed per page.
    """

    def __init__(
        self, lang: str = "eng", *, command: str = "tesseract", timeout: float = 120.0
    ) -> None:
        self._lang = lang
        self._command = command
        self._timeout = timeout

    def __repr__(self) -> str:
        return f"TesseractOCR(lang={self._lang!r})"

    def __call__(self, image: bytes) -> str:
        """Return the text in ``image``.

        Raises:
            ExtractionError: If Tesseract is missing, fails or takes too long.
        """
        try:
            done = subprocess.run(
                [self._command, "stdin", "stdout", "-l", self._lang],
                input=image,
                capture_output=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExtractionError(
                f"cannot run {self._command!r}: {type(exc).__name__}. Is Tesseract installed?",
                context={"wrapped": type(exc).__name__},
            ) from exc
        if done.returncode != 0:
            reason = done.stderr.decode("utf-8", "replace").strip()
            raise ExtractionError(
                f"Tesseract failed: {reason[:300]}", context={"returncode": done.returncode}
            )
        return done.stdout.decode("utf-8", "replace")


def render_pdf_pages(path: Path, pages: Sequence[int], *, dpi: int = 300) -> Iterator[bytes]:
    """Yield the given zero-based pages of a PDF as PNG images.

    Raises:
        ExtractionError: If the ``ocr`` extra is not installed.
    """
    try:
        import PIL.Image  # noqa: F401  (pypdfium2 needs it for to_pil)
        import pypdfium2
    except ImportError as exc:
        raise ExtractionError(
            "OCR of PDF files needs pip install 'fifty-rag[ocr]'", context={"file": path.name}
        ) from exc
    for index in pages:
        buffer = io.BytesIO()
        with _pdfium_lock:
            document = pypdfium2.PdfDocument(path)
            try:
                document[index].render(scale=dpi / 72).to_pil().save(buffer, "PNG")
            finally:
                document.close()
        yield buffer.getvalue()


__all__ = ["OCR", "TesseractOCR", "render_pdf_pages"]
