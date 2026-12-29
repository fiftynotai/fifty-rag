"""Every file format besides PDF, DOCX, TXT and Markdown, and OCR."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pytest

from fifty_rag import DocumentMetadata, ExtractionError, TesseractOCR, chunk_document
from fifty_rag.errors import EmptyDocumentError
from fifty_rag.ingest import IngestedDocument, find_documents, ingest_document, ingest_text
from tests.ingest.synthetic import make_blank_pdf


def _load(path: Path, **options: object) -> IngestedDocument:
    return ingest_document(path, DocumentMetadata(doc_id="d"), **options)  # type: ignore[arg-type]


def _zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


# --- HTML ---------------------------------------------------------------------


def test_html(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text(
        """<!doctype html><html><head><title>Help
        centre</title><style>p {color: red}</style><script>if (a < b) hide()</script></head>
        <body><nav><ul><li>Home</li></ul></nav><h1><span>Refunds</span></h1>
        <p>Paid within <b>30</b>&nbsp;days &amp; free.<br>Ask us.</p>
        <h2>Fees</h2><ul><li>One</li><li>Two</li></ul>
        <table><tr><th>Plan</th><th>Price</th></tr><tr><td>Pro</td><td>$9</td></tr></table>
        <svg/><select><option>x</option></select><footer>Contact</footer></body></html>"""
    )
    doc = _load(path)
    assert doc.metadata.title == "Help centre"
    assert "Paid within 30 days & free.\nAsk us." in doc.text
    assert "- One\n- Two\n" in doc.text
    assert "Plan | Price\nPro | $9\n" in doc.text
    assert "Contact" in doc.text
    for hidden in ("Home", "hide", "color", "option", "Help centre"):
        assert hidden not in doc.text
    assert [c.heading_path for c in chunk_document(doc)] == [("Refunds",), ("Refunds", "Fees")]


def test_html_text_and_own_title() -> None:
    meta = DocumentMetadata(doc_id="d", title="Mine")
    doc = ingest_text("<title>Theirs</title><h1>A</h1>body", meta, ext="html")
    assert doc.metadata.title == "Mine"
    assert chunk_document(doc)[0].heading_path == ("A",)


@pytest.mark.parametrize(
    "data",
    [
        '<meta charset="windows-1256"><p>سياسة</p>'.encode("windows-1256"),
        "<p>سياسة</p>".encode("utf-16"),
        "<p>سياسة</p>".encode(),
    ],
)
def test_html_encodings(tmp_path: Path, data: bytes) -> None:
    (tmp_path / "a.htm").write_bytes(data)
    assert _load(tmp_path / "a.htm").text == "سياسة"


# --- office files ---------------------------------------------------------------


def test_pptx_slides_in_order_with_tables_and_notes(tmp_path: Path) -> None:
    ns = (
        'xmlns:p="urn:p" xmlns:a="urn:a" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    )
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    def shape(kind: str, *lines: str) -> str:
        body = "".join(f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>" for line in lines)
        placeholder = f'<p:nvSpPr><p:nvPr><p:ph type="{kind}"/></p:nvPr></p:nvSpPr>' if kind else ""
        return f"<p:sp>{placeholder}<p:txBody>{body}</p:txBody></p:sp>"

    def slide(*shapes: str) -> str:
        return (
            f"<p:sld {ns}><!-- c --><p:cSld><p:spTree>{''.join(shapes)}</p:spTree></p:cSld></p:sld>"
        )

    def rels(**targets: str) -> str:
        items = "".join(
            f'<Relationship Id="{i}" Type="{rel}/{t.split("|")[0]}" Target="{t.split("|")[1]}"/>'
            for i, t in targets.items()
        )
        return f"<Relationships>{items}</Relationships>"

    cell = "<a:tc><a:txBody><a:p><a:r><a:t>{}</a:t></a:r></a:p></a:txBody></a:tc>"
    table = (
        "<p:graphicFrame><a:tbl><a:tr>"
        + cell.format("Q1")
        + cell.format("12")
        + "</a:tr></a:tbl></p:graphicFrame>"
    )
    path = _zip(
        tmp_path / "deck.pptx",
        {
            "ppt/presentation.xml": f'<p:presentation {ns}><p:sldIdLst><p:sldId id="1" r:id="b"/><p:sldId id="2" r:id="a"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": rels(
                a="slide|slides/slide1.xml", b="slide|/ppt/slides/slide2.xml"
            ),
            "ppt/slides/slide1.xml": slide(
                shape("sldNum", "7"), shape("", "First", "Second"), table
            ),
            "ppt/slides/slide2.xml": slide(shape("body", "Hello"), shape("title", "Wel", "come")),
            "ppt/slides/_rels/slide2.xml.rels": rels(n="notesSlide|../notesSlides/n.xml"),
            "ppt/notesSlides/n.xml": slide(shape("sldNum", "1"), shape("body", "Say hi")),
        },
    )
    doc = _load(path)
    assert [p.text for p in doc.pages] == [
        "# Wel come\n\nHello\n\nNotes: Say hi",
        "First\nSecond\n\nQ1 | 12",
    ]
    assert chunk_document(doc)[0].heading_path == ("Wel come",)


def test_docx_headings_in_any_language_of_word(tmp_path: Path) -> None:
    path = _zip(
        tmp_path / "a.docx",
        {
            "word/styles.xml": '<w:style w:type="paragraph" w:styleId="berschrift2"><w:name w:val="heading 2"/></w:style>'
            '<w:style w:styleId="Text"><w:name w:val="Body Text"/></w:style>',
            "word/document.xml": '<w:p><w:pPr><w:pStyle w:val="berschrift2"/></w:pPr><w:r><w:t>Fees</w:t></w:r></w:p>'
            '<w:p><w:pPr><w:pStyle w:val="Text"/></w:pPr><w:r><w:t>Ten euros.</w:t></w:r></w:p>',
        },
    )
    doc = _load(path)
    assert doc.text == "## Fees\nTen euros."
    assert chunk_document(doc)[0].heading_path == ("Fees",)


def test_odt(tmp_path: Path) -> None:
    path = _zip(
        tmp_path / "a.odt",
        {
            "content.xml": '<d xmlns:t="urn:t"><t:tracked-changes><t:p>gone</t:p></t:tracked-changes>'
            '<t:h t:outline-level="2">Leave</t:h><t:p>Twenty <t:span>five</t:span><t:s/>days.</t:p></d>'
        },
    )
    assert _load(path).text == "## Leave\n\nTwenty five days."


def test_epub_follows_the_reading_order(tmp_path: Path) -> None:
    path = _zip(
        tmp_path / "book.epub",
        {
            "META-INF/container.xml": '<c xmlns="urn:c"><rootfile full-path="OPS/book.opf"/></c>',
            "OPS/book.opf": '<package xmlns="urn:o" xmlns:dc="urn:d"><dc:title>My Book</dc:title>'
            '<manifest><item id="a" href="a.xhtml"/><item id="b" href="text/b%201.xhtml"/><item id="n" href="n.xhtml"/></manifest>'
            '<spine><itemref idref="b"/><itemref idref="a"/><itemref idref="n" linear="no"/></spine></package>',
            "OPS/a.xhtml": "<html><head><title/></head><body><h1>Two</h1><p>later</p></body></html>",
            "OPS/text/b 1.xhtml": "<html><body><h1>One</h1><p>first</p></body></html>",
            "OPS/n.xhtml": "<p>extra</p>",
        },
    )
    doc = _load(path)
    assert doc.metadata.title == "My Book"
    assert doc.text == "# One\n\nfirst\n\n# Two\n\nlater"


def test_xlsx(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.title = "Prices"
    for row in (["Plan", "Price", None], [], ["Pro", 9.5, "new"], ["Free", 0, None]):
        book.active.append(row)
    book.create_sheet("Empty")
    book.save(tmp_path / "a.xlsx")
    doc = _load(tmp_path / "a.xlsx")
    assert [p.text for p in doc.pages] == [
        "# Prices\n\nPlan: Pro | Price: 9.5 | new\nPlan: Free | Price: 0",
        "",
    ]


# --- data and mail ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("a.csv", 'Name,Note\nAda,"two\nlines, one cell"\n\n,only note\n'),
        ("a.csv", "\ufeffName;Note\r\nAda;two lines, one cell\r\n;only note\r\n"),
        ("a.tsv", "Name\tNote\nAda\ttwo lines, one cell\n\tonly note\n"),
    ],
)
def test_csv(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / name).write_text(text, newline="")
    assert _load(tmp_path / name).text == "Name: Ada | Note: two lines, one cell\nNote: only note"


def test_csv_with_only_one_row(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("just,this")
    assert _load(tmp_path / "a.csv").text == "just | this"


def test_json(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text(
        '[{"id": 1, "user": {"name": "Ada", "tags": ["x", "y"], "none": null}}, {"id": 2, "ok": false}]'
    )
    assert (
        _load(tmp_path / "a.json").text
        == "id: 1\nuser.name: Ada\nuser.tags: x, y\n\nid: 2\nok: False"
    )
    (tmp_path / "a.jsonl").write_text('{"q": "one"}\n\n{"q": "two\u2028"}\n')
    assert _load(tmp_path / "a.jsonl").text.startswith("q: one\n\nq: two")


def test_email(tmp_path: Path) -> None:
    head = b"From: a@example.com\r\nTo: b@example.com\r\nSubject: =?utf-8?q?Caf=C3=A9?=\r\n"
    (tmp_path / "a.eml").write_bytes(head + b"\r\nHello there.\r\n")
    doc = _load(tmp_path / "a.eml")
    assert doc.metadata.title == "Café"
    assert doc.text == "From: a@example.com\nTo: b@example.com\nSubject: Café\n\nHello there."
    (tmp_path / "b.eml").write_bytes(
        head + b"Content-Type: text/html\r\n\r\n<h1>Hi</h1><script>x</script><p>There</p>"
    )
    assert _load(tmp_path / "b.eml").text.endswith("# Hi\n\nThere")


@pytest.mark.parametrize(
    "name",
    ["a.pptx", "a.odt", "a.epub", "a.xlsx", "a.json", "a.jsonl", "a.docx", "a.pdf", "a.csv"],
)
def test_damaged_files_raise_extraction_error(tmp_path: Path, name: str) -> None:
    for data in (b"\xff{not a real file", b"PK\x03\x04broken"):
        (tmp_path / name).write_bytes(data)
        if name == "a.csv" and data.startswith(b"PK"):
            continue  # valid text
        with pytest.raises(ExtractionError):
            _load(tmp_path / name)
    _zip(tmp_path / name, {"other.xml": "<a/>"})
    with pytest.raises(ExtractionError):
        _load(tmp_path / name)


# --- own readers and OCR ------------------------------------------------------------


def test_own_loader_adds_or_replaces_a_format(tmp_path: Path) -> None:
    (tmp_path / "a.RTF").write_text("x")
    (tmp_path / "a.txt").write_text("x")
    loaders = {".rtf": lambda p: f"# From {p.name}\n\nbody", ".txt": lambda p: "mine"}
    doc = _load(tmp_path / "a.RTF", loaders=loaders)
    assert doc.ext == "rtf"
    assert chunk_document(doc)[0].heading_path == ("From a.RTF",)
    assert _load(tmp_path / "a.txt", loaders=loaders).text == "mine"
    assert [p.name for p in find_documents(tmp_path, extra_suffixes=loaders)] == ["a.RTF", "a.txt"]


def test_failing_loader_raises_extraction_error(tmp_path: Path) -> None:
    (tmp_path / "a.x").write_text("x")
    with pytest.raises(ExtractionError, match="ZeroDivisionError"):
        _load(tmp_path / "a.x", loaders={".x": lambda p: str(1 / 0)})


def test_images_need_ocr(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"image bytes")
    with pytest.raises(ExtractionError, match="unsupported"):
        _load(tmp_path / "a.png")
    assert _load(tmp_path / "a.png", ocr=lambda image: image.decode()).text == "image bytes"


def test_only_pdf_pages_without_text_go_to_ocr(tmp_path: Path) -> None:
    pytest.importorskip("pypdfium2")
    path = make_blank_pdf(tmp_path / "scan.pdf") or tmp_path / "scan.pdf"
    seen: list[bytes] = []

    def ocr(image: bytes) -> str:
        seen.append(image)
        return "scanned words"

    with pytest.raises(EmptyDocumentError, match="OCR"):
        _load(path)
    assert "scanned words" in _load(path, ocr=ocr).text
    assert seen
    assert all(image.startswith(b"\x89PNG") for image in seen)


def test_tesseract_errors(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError, match="installed"):
        TesseractOCR(command="no-such-program")(b"")


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")
def test_tesseract_reads_a_scan(tmp_path: Path) -> None:
    pytest.importorskip("pypdfium2")
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1200, 300), "white")
    ImageDraw.Draw(image).text(
        (60, 90), "Refund window", fill="black", font=ImageFont.load_default(96)
    )
    image.save(tmp_path / "a.png")
    image.save(tmp_path / "a.pdf", resolution=150)
    for name in ("a.png", "a.pdf"):
        assert "Refund window" in _load(tmp_path / name, ocr=TesseractOCR()).text
    with pytest.raises(ExtractionError, match="Tesseract failed"):
        TesseractOCR()(b"not an image")
