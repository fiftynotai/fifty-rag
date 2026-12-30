"""Who reads scanned pages: Tesseract by default, an AI model only when chosen."""

from __future__ import annotations

import base64
import io
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont, features

from fifty_rag import (
    ApiOCR,
    DocumentMetadata,
    ExtractionError,
    FakeEmbedder,
    InMemoryStore,
    RagPipeline,
    TesseractOCR,
    chunk_document,
    ingest_document,
)
from fifty_rag.ingest import IngestedDocument
from fifty_rag.ingest.ocr import DEFAULT_OCR
from tests.ingest.synthetic import make_text_pdf

ENGLISH = [
    "Customer refund policy",
    "A customer can ask for a refund within thirty days",
    "The original receipt must come with the request",
    "The amount is paid to the same bank account",
]
ARABIC = [
    "سياسة استرداد الأموال للعملاء",
    "يمكن للعميل طلب استرداد المبلغ خلال ثلاثين يوما",
    "يجب تقديم الإيصال الأصلي مع الطلب",
    "يتم تحويل المبلغ إلى الحساب البنكي نفسه",
]
FONT = next(
    (
        path
        for path in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        )
        if Path(path).exists()
    ),
    None,
)
needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None or FONT is None, reason="needs Tesseract and a font"
)


def _scan(lines: list[str], *, turned: int = 0) -> Image.Image:
    page = Image.new("RGB", (1700, 2200), "white")
    if lines:
        assert FONT is not None
        font = ImageFont.truetype(FONT, 48)
        for i, line in enumerate(lines * 3):
            ImageDraw.Draw(page).text((120, 120 + i * 90), line, fill="black", font=font)
    return page.rotate(turned, expand=True)


def _bytes(page: Image.Image, kind: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    page.save(buffer, kind)
    return buffer.getvalue()


def _load(path: Path, **options: Any) -> IngestedDocument:
    return ingest_document(path, DocumentMetadata(doc_id="d"), **options)


def _mixed_pdf(path: Path) -> Path:
    return make_text_pdf(path, ["Typed page.", ""]) or path


@pytest.fixture
def no_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DEFAULT_OCR, "_command", "no-such-program")
    monkeypatch.setattr(DEFAULT_OCR, "_installed", None)


# --- Tesseract, the default -----------------------------------------------------


@needs_tesseract
def test_scans_are_read_without_any_setup(tmp_path: Path) -> None:
    _scan(ENGLISH).save(tmp_path / "scan.pdf", resolution=200)
    rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore())
    assert rag.index(tmp_path).documents == 1
    assert "within thirty days" in rag.search("refund").chunks[0].text


@needs_tesseract
def test_sideways_pages_are_turned() -> None:
    assert "original receipt" in TesseractOCR()(_bytes(_scan(ENGLISH, turned=90)))


@needs_tesseract
@pytest.mark.skipif(not features.check("raqm"), reason="cannot draw Arabic")
def test_arabic_is_detected() -> None:
    ocr = TesseractOCR()
    image = _bytes(_scan(ARABIC))
    if "ara" in ocr._languages():
        text = ocr(image)
        assert "استرداد" in text
        assert "الحساب" in text
    else:
        with pytest.raises(ExtractionError, match="looks Arabic.*tesseract-ocr-ara"):
            ocr(image)


@needs_tesseract
def test_blank_page_and_broken_image() -> None:
    assert TesseractOCR()(_bytes(_scan([]))).strip() == ""
    with pytest.raises(ExtractionError, match="Tesseract failed"):
        TesseractOCR()(b"not an image")


@pytest.mark.usefixtures("no_tesseract")
def test_missing_tesseract_says_what_to_do(tmp_path: Path) -> None:
    _scan([]).save(tmp_path / "scan.pdf")
    with pytest.raises(ExtractionError, match=r"brew install tesseract.*ocr=None"):
        _load(tmp_path / "scan.pdf")
    rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore())
    (skipped,) = rag.index(tmp_path, on_error="skip").skipped
    assert "not installed" in skipped.reason


@pytest.mark.usefixtures("no_tesseract")
def test_missing_tesseract_does_not_lose_the_typed_pages(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _mixed_pdf(tmp_path / "mixed.pdf")
    with caplog.at_level(logging.WARNING):
        assert _load(path).text == "Typed page."
    assert "1 of 2 pages have no text" in caplog.text
    with pytest.raises(ExtractionError, match="not installed"):  # asked for by name
        _load(path, ocr=TesseractOCR(command="no-such-program"))


def test_installing_tesseract_later_reads_the_pages_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mixed_pdf(tmp_path / "mixed.pdf")
    (tmp_path / "a.txt").write_text("text")
    rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore())
    monkeypatch.setattr(TesseractOCR, "available", False)
    rag.index(tmp_path)
    assert rag.index(tmp_path).unchanged == 2
    monkeypatch.setattr(TesseractOCR, "available", True)
    monkeypatch.setattr(TesseractOCR, "__call__", lambda self, image: "scanned words")
    result = rag.index(tmp_path)
    assert (result.documents, result.unchanged) == (1, 1)
    assert rag.search("scanned", mode="keyword").chunks[0].citation.page_numbers == (2,)


def test_images_in_a_folder_need_an_engine_of_your_choice(tmp_path: Path) -> None:
    (tmp_path / "logo.png").write_bytes(b"x")
    (tmp_path / "a.txt").write_text("text")
    rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore())
    assert rag.index(tmp_path).documents == 1
    rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore(), ocr=lambda image: "logo")
    assert rag.index(tmp_path).documents == 2


# --- AI models --------------------------------------------------------------------


class _Model:
    """A stand-in for the provider that records what it was sent."""

    def __init__(self, *replies: str, reason: str = "stop", status: int = 200) -> None:
        self.replies, self.reason, self.status = list(replies), reason, status
        self.urls: list[str] = []
        self.images: list[bytes] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer sk-hidden"
        self.urls.append(str(request.url))
        (message,) = json.loads(request.content)["messages"]
        head, _, data = message["content"][1]["image_url"]["url"].partition(",")
        self.images.append(base64.b64decode(data))
        kind = head.removeprefix("data:image/").removesuffix(";base64")
        assert Image.open(io.BytesIO(self.images[-1])).format == kind.upper()
        choice = {"message": {"content": self.replies.pop(0)}, "finish_reason": self.reason}
        return httpx.Response(self.status, json={"choices": [choice]})

    def ocr(self) -> ApiOCR:
        return ApiOCR(
            base_url="http://test/v1",
            api_key="sk-hidden",
            model="m",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self)),
        )


def test_only_scanned_pages_are_sent(tmp_path: Path) -> None:
    model = _Model("# Signed\n\nBy Ada")
    doc = _load(_mixed_pdf(tmp_path / "mixed.pdf"), ocr=model.ocr())
    assert [p.text for p in doc.pages] == ["Typed page.", "# Signed\n\nBy Ada"]
    assert len(model.images) == 1


def test_headings_the_model_finds_are_used(tmp_path: Path) -> None:
    _scan([]).save(tmp_path / "scan.pdf")
    doc = _load(tmp_path / "scan.pdf", ocr=_Model("# Refunds\n\nPaid monthly.").ocr())
    assert chunk_document(doc)[0].heading_path == ("Refunds",)


def test_pages_go_to_the_given_address() -> None:
    model = _Model("text")
    ocr = model.ocr()
    assert ocr(_bytes(_scan([]))) == "text"
    assert model.urls == ["http://test/v1/chat/completions"]
    assert repr(ocr) == "ApiOCR(base_url='http://test/v1', model='m')"


def test_a_page_nothing_was_read_on_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    doc = _load(_mixed_pdf(tmp_path / "mixed.pdf"), ocr=lambda image: " ")
    assert doc.pages[0].text == "Typed page."
    assert "mixed.pdf: no text was found on scanned pages [2]" in caplog.text


@pytest.mark.parametrize(
    ("reply", "text"),
    [("NO_TEXT", ""), ("NO_TEXT.", ""), ("```markdown\n# A\nb\n```", "# A\nb"), (" a ", "a")],
)
def test_replies_are_cleaned(reply: str, text: str) -> None:
    assert _Model(reply).ocr()(_bytes(_scan([]))) == text


def test_other_image_types_are_converted_page_by_page() -> None:
    assert _Model("jpeg").ocr()(_bytes(_scan([]), "JPEG")) == "jpeg"
    assert _Model("bmp").ocr()(_bytes(_scan([]), "BMP")) == "bmp"
    fax = io.BytesIO()
    _scan([]).save(fax, "TIFF", save_all=True, append_images=[_scan([])])
    assert _Model("one", "two").ocr()(fax.getvalue()) == "one\n\ntwo"
    with pytest.raises(ExtractionError, match="cannot read the image"):
        _Model().ocr()(b"nonsense")


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (_Model("half a pa", reason="length"), "did not finish"),
        (_Model("x", reason="content_filter"), "did not finish"),
        (_Model("", reason="stop"), "no text"),
        (_Model("x", status=401), "401"),
    ],
)
def test_model_failures_are_errors_not_missing_text(model: _Model, message: str) -> None:
    with pytest.raises(ExtractionError, match=message) as error:
        model.ocr()(_bytes(_scan([])))
    assert "sk-hidden" not in repr(error.value)
