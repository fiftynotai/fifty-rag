"""Builds minimal PDF and DOCX files from strings."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path


def _assemble_pdf(objs: list[tuple[int, bytes]]) -> bytes:
    """Serialize numbered PDF objects into a minimal, valid PDF with an xref."""
    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for num, body in sorted(objs):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    max_num = max(offsets)
    out += b"xref\n0 " + str(max_num + 1).encode() + b"\n0000000000 65535 f \n"
    for num in range(1, max_num + 1):
        out += f"{offsets.get(num, 0):010d} 00000 n \n".encode()
    out += (
        b"trailer\n<< /Size " + str(max_num + 1).encode() + b" /Root 1 0 R >>\n"
        b"startxref\n" + str(xref_pos).encode() + b"\n%%EOF"
    )
    return bytes(out)


def _build_latin_pdf_bytes(text_per_page: list[str]) -> bytes:
    """Assemble a minimal multi-page PDF with a Helvetica (Latin) text layer."""
    n_pages = len(text_per_page)
    page_ids = [3 + 2 * i for i in range(n_pages)]
    content_ids = [4 + 2 * i for i in range(n_pages)]

    objs: list[tuple[int, bytes]] = []
    objs.append((1, b"<< /Type /Catalog /Pages 2 0 R >>"))
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode()
    objs.append(
        (
            2,
            b"<< /Type /Pages /Kids ["
            + kids
            + b"] /Count "
            + str(n_pages).encode()
            + b" /MediaBox [0 0 612 792] >>",
        )
    )
    for i, text in enumerate(text_per_page):
        pid, cid = page_ids[i], content_ids[i]
        objs.append(
            (
                pid,
                b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 "
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> "
                b"/Contents " + str(cid).encode() + b" 0 R >>",
            )
        )
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = b"BT /F1 12 Tf 72 720 Td (" + esc.encode("latin-1", "replace") + b") Tj ET"
        objs.append(
            (
                cid,
                b"<< /Length "
                + str(len(stream)).encode()
                + b" >>\nstream\n"
                + stream
                + b"\nendstream",
            )
        )
    return _assemble_pdf(objs)


def _build_arabic_pdf_bytes(text_per_page: list[str]) -> bytes:
    """Assemble a PDF whose Arabic text round-trips via an embedded ToUnicode CMap.

    Each unique codepoint across all pages is assigned a 2-byte show-code; a single
    ToUnicode CMap maps those codes back to the original Unicode. The content
    streams emit hex-coded strings so ``page.extract_text()`` recovers the exact
    codepoints. Glyph rendering is irrelevant for our purpose (codepoint fidelity).
    """
    all_chars: list[str] = []
    for page in text_per_page:
        for ch in page:
            if ch not in all_chars:
                all_chars.append(ch)
    code_for = {ch: i + 1 for i, ch in enumerate(all_chars)}

    bfchar = [
        f"<{code:04X}> <{ch.encode('utf-16-be').hex().upper()}>" for ch, code in code_for.items()
    ]
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        f"{len(bfchar)} beginbfchar\n" + "\n".join(bfchar) + "\nendbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend"
    ).encode("latin-1")

    n_pages = len(text_per_page)
    page_ids = [10 + 2 * i for i in range(n_pages)]
    content_ids = [11 + 2 * i for i in range(n_pages)]

    objs: list[tuple[int, bytes]] = []
    objs.append((1, b"<< /Type /Catalog /Pages 2 0 R >>"))
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode()
    objs.append(
        (
            2,
            b"<< /Type /Pages /Kids ["
            + kids
            + b"] /Count "
            + str(n_pages).encode()
            + b" /MediaBox [0 0 612 792] >>",
        )
    )
    # Type0 composite font (obj 5) with Identity-H encoding + ToUnicode (obj 6)
    # + a CIDFontType2 descendant (obj 7).
    objs.append(
        (
            5,
            b"<< /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /Identity-H "
            b"/DescendantFonts [7 0 R] /ToUnicode 6 0 R >>",
        )
    )
    objs.append(
        (
            6,
            b"<< /Length " + str(len(cmap)).encode() + b" >>\nstream\n" + cmap + b"\nendstream",
        )
    )
    objs.append(
        (
            7,
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica "
            b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
            b"/CIDToGIDMap /Identity /DW 1000 >>",
        )
    )
    for i, text in enumerate(text_per_page):
        pid, cid = page_ids[i], content_ids[i]
        objs.append(
            (
                pid,
                b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> "
                b"/Contents " + str(cid).encode() + b" 0 R >>",
            )
        )
        codes_hex = "".join(f"{code_for[ch]:04X}" for ch in text)
        stream = b"BT /F1 12 Tf 72 720 Td <" + codes_hex.encode("latin-1") + b"> Tj ET"
        objs.append(
            (
                cid,
                b"<< /Length "
                + str(len(stream)).encode()
                + b" >>\nstream\n"
                + stream
                + b"\nendstream",
            )
        )
    return _assemble_pdf(objs)


def make_text_pdf(path: Path, text_per_page: list[str]) -> Path:
    """Write a born-digital PDF with extractable Latin text to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_build_latin_pdf_bytes(text_per_page))
    return path


def make_arabic_pdf(path: Path, text_per_page: list[str]) -> Path:
    """Write a born-digital PDF whose Arabic codepoints round-trip via ToUnicode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_build_arabic_pdf_bytes(text_per_page))
    return path


def make_blank_pdf(path: Path) -> Path:
    """Write a valid PDF with a single page and NO text layer (empty-text case)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    objs = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>"),
    ]
    path.write_bytes(_assemble_pdf(objs))
    return path


def make_docx(path: Path, body_text: str) -> Path:
    """Write a minimal DOCX (zip with ``word/document.xml``) to ``path`` (UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>" + body_text + "</w:t></w:r></w:p></w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        z.writestr("word/document.xml", doc_xml.encode("utf-8"))
    path.write_bytes(buf.getvalue())
    return path
