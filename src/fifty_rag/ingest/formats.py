"""Readers for office, web, data and mail formats. Each returns an :class:`Extracted`.

Headings become Markdown ``#`` lines, so every format is split along its headings the same way.
"""

from __future__ import annotations

import csv
import io
import json
import posixpath
import re
import zipfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from email import message_from_bytes, policy
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Final
from urllib.parse import unquote
from xml.etree import ElementTree

from fifty_rag.errors import ExtractionError


@dataclass(frozen=True)
class Extracted:
    """Raw text read from a file."""

    pages: Sequence[str]
    """One text per page, slide or sheet; a single one for formats without pages."""
    markdown: bool = False
    """Whether lines starting with ``#`` are headings."""
    title: str | None = None
    """The title the file gives itself."""


def decode(data: bytes, name: str) -> str:
    """Decode text as UTF-8, or as UTF-16 when it starts with that byte-order mark.

    Raises:
        ExtractionError: If the bytes are neither.
    """
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise ExtractionError(
            f"cannot read text file {name!r}, save it as UTF-8: {exc}", context={"file": name}
        ) from exc


def _one_line(text: object) -> str:
    return " ".join(str(text).split())


# --- HTML -----------------------------------------------------------------------------------

_HEADINGS: Final = {f"h{n}": n for n in range(1, 7)}
_BLOCKS: Final = frozenset(
    [
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "br",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "header",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "summary",
        "table",
        "tbody",
        "tfoot",
        "thead",
        "tr",
        "ul",
    ]
)
_SKIPPED: Final = frozenset(
    ["button", "nav", "noscript", "script", "select", "style", "svg", "template"]
)
_PRE_RE: Final = re.compile(r"(^```$.*?^```$)", re.MULTILINE | re.DOTALL)
_CHARSET_RE: Final = re.compile(rb"""charset\s*=\s*["']?\s*([\w-]+)""", re.IGNORECASE)


class _HtmlText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.title = ""
        self._in_title = False
        self._skipping: str | None = None
        self._depth = 0
        self._pre = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipping:
            self._depth += tag == self._skipping
        elif tag in _SKIPPED:
            self._skipping, self._depth = tag, 1
        elif tag == "title":
            self._in_title = True
        elif tag in _HEADINGS:
            self.out.append("\n\n" + "#" * _HEADINGS[tag] + " ")
        elif tag in _BLOCKS:
            self.out.append("\n\n" if tag in ("p", "table") else "\n")
            if tag == "li":
                self.out.append("- ")
            if tag == "pre":
                self._pre += 1
                self.out.append("\n```\n" if self._pre == 1 else "")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in _SKIPPED:  # <svg/> has no end tag to wait for
            self.handle_starttag(tag, attrs)
            if tag not in ("br", "hr"):
                self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            self._depth -= tag == self._skipping
            if self._depth <= 0:
                self._skipping = None
        elif tag == "title":
            self._in_title = False
        elif tag in _HEADINGS or tag in ("p", "table"):
            self.out.append("\n\n")
        elif tag in _BLOCKS and tag not in ("li", "tr"):  # the next one starts a new line
            self.out.append("\n")
            if tag == "pre" and self._pre:
                self._pre -= 1
                self.out.append("```\n\n" if self._pre == 0 else "")

    def handle_data(self, data: str) -> None:
        if self._skipping:
            return
        if self._in_title:
            self.title += data
        else:
            self.out.append(data if self._pre else re.sub(r"\s+", " ", data))


def html_to_markdown(source: str) -> tuple[str, str | None]:
    """Return the readable text of an HTML page, with ``#`` headings, and its title."""
    parser = _HtmlText()
    parser.feed(source)
    parser.close()
    parts = _PRE_RE.split("".join(parser.out))
    for i in range(0, len(parts), 2):  # the odd ones are code, where spacing matters
        lines = [re.sub(r"^\| ", "", line.strip()) for line in parts[i].split("\n")]
        # A heading whose text is in a block of its own would leave its marker on another line.
        parts[i] = re.sub(r"^(#{1,6})\n+(?=[^\s#])", r"\1 ", "\n".join(lines), flags=re.MULTILINE)
    return "".join(parts), _one_line(parser.title) or None


def _decode_html(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        declared = _CHARSET_RE.search(data[:4096])
        try:
            return data.decode(declared[1].decode() if declared else "cp1252", "replace")
        except LookupError:
            return data.decode("cp1252", "replace")


def read_html(path: Path) -> Extracted:
    """Read a web page. Menus, scripts and styles are left out."""
    text, title = html_to_markdown(_decode_html(path.read_bytes()))
    return Extracted([text], markdown=True, title=title)


# --- Zipped XML: PowerPoint, OpenDocument, EPUB ---------------------------------------------


def _local(element: ElementTree.Element) -> str:
    """Tag name without its namespace. Comments have a function as their tag."""
    return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else ""


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    return ElementTree.fromstring(archive.read(name))


def _relations(archive: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """Return ``{id: (type, path)}`` for the parts that ``part`` links to."""
    folder, name = posixpath.split(part)
    rels = f"{folder}/_rels/{name}.rels"
    if rels not in archive.namelist():
        return {}
    return {
        r.get("Id", ""): (
            r.get("Type", "").rpartition("/")[2],
            posixpath.normpath(posixpath.join("/", folder, r.get("Target", ""))).lstrip("/"),
        )
        for r in _xml(archive, rels)
    }


def _drawing_text(element: ElementTree.Element) -> str:
    """Join the text of a shape: a line per paragraph, and ``|`` between table cells."""
    if _local(element) == "tr":
        cells = [_one_line(_drawing_text(c)) for c in element if _local(c) == "tc"]
        return " | ".join(cells)
    if _local(element) == "p":
        parts = [
            (e.text or "") if _local(e) == "t" else " "
            for e in element.iter()
            if _local(e) in ("t", "br")
        ]
        return "".join(parts)
    return "\n".join(text for child in element if (text := _drawing_text(child)).strip())


def _slide_text(root: ElementTree.Element, *, notes: bool = False) -> str:
    title, body = "", []
    for shape in root.iter():
        if _local(shape) not in ("sp", "graphicFrame"):
            continue
        kind = next((e.get("type", "body") for e in shape.iter() if _local(e) == "ph"), "")
        if kind in ("sldNum", "dt", "ftr", "hdr", "sldImg") or (notes and kind != "body"):
            continue
        text = _drawing_text(shape)
        if kind in ("title", "ctrTitle") and not title:
            title = _one_line(text)
        elif text:
            body.append(text)
    return "\n\n".join(([f"# {title}"] if title else []) + body)


def read_pptx(path: Path) -> Extracted:
    """Read a PowerPoint file: a page per slide, in order, with its speaker notes."""
    pages = []
    with zipfile.ZipFile(path) as archive:
        main = "ppt/presentation.xml"
        relations = _relations(archive, main)
        for item in _xml(archive, main).iter():
            if _local(item) != "sldId":
                continue
            relation = next(v for k, v in item.attrib.items() if k.endswith("}id"))
            slide = relations[relation][1]
            text = _slide_text(_xml(archive, slide))
            for kind, target in _relations(archive, slide).values():
                if kind == "notesSlide":
                    notes = _slide_text(_xml(archive, target), notes=True)
                    text += f"\n\nNotes: {notes}" if notes else ""
            pages.append(text)
    return Extracted(pages, markdown=True)


def _odt_text(element: ElementTree.Element) -> str:
    parts = [element.text or ""]
    for child in element:
        name = _local(child)
        if name in ("line-break", "tab", "s"):
            parts.append(" ")
        elif name not in ("annotation", "note"):
            parts.append(_odt_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def read_odt(path: Path) -> Extracted:
    """Read an OpenDocument text file (LibreOffice Writer)."""
    lines = []
    with zipfile.ZipFile(path) as archive:
        body = _xml(archive, "content.xml")
    deleted = {id(e) for c in body.iter() if _local(c) == "tracked-changes" for e in c.iter()}
    for element in body.iter():
        name = _local(element)
        if name not in ("h", "p") or id(element) in deleted:
            continue
        text = _one_line(_odt_text(element))
        if name == "h" and text:
            level = next((v for k, v in element.attrib.items() if k.endswith("outline-level")), "1")
            text = "\n" + "#" * min(int(level), 6) + f" {text}\n"
        lines.append(text)
    return Extracted(["\n".join(lines)], markdown=True)


def read_epub(path: Path) -> Extracted:
    """Read an e-book, chapter after chapter. It has no fixed pages, so it is one page."""
    with zipfile.ZipFile(path) as archive:
        container = _xml(archive, "META-INF/container.xml")
        package = next(e.get("full-path", "") for e in container.iter() if _local(e) == "rootfile")
        root = _xml(archive, package)
        title = next((e.text for e in root.iter() if _local(e) == "title" and e.text), None)
        files = {e.get("id"): e.get("href", "") for e in root.iter() if _local(e) == "item"}
        chapters = []
        for item in root.iter():
            if _local(item) == "itemref" and item.get("linear") != "no":
                href = unquote(files[item.get("idref")])
                name = posixpath.normpath(posixpath.join(posixpath.dirname(package), href))
                chapters.append(html_to_markdown(_decode_html(archive.read(name)))[0])
    return Extracted(["\n\n".join(chapters)], markdown=True, title=title)


# --- Tables and data ------------------------------------------------------------------------


def _table(rows: Iterable[Sequence[object]]) -> str:
    """Write each row as ``column: value`` pairs, so it makes sense in a chunk of its own."""
    filled = ([_one_line("" if c is None else c) for c in row] for row in rows)
    lines = (row for row in filled if any(row))
    header = next(lines, [])
    text = []
    for row in lines:
        names = header + [""] * (len(row) - len(header))
        pairs = zip(names, row, strict=False)
        text.append(" | ".join(f"{name}: {v}" if name else v for name, v in pairs if v))
    return "\n".join(text) or " | ".join(filter(None, header))


def read_csv(path: Path) -> Extracted:
    """Read a CSV or TSV file. The first row holds the column names."""
    text = decode(path.read_bytes(), path.name)
    first = text.lstrip().partition("\n")[0]
    delimiter = max(",;\t|", key=first.count)
    return Extracted([_table(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))])


def read_xlsx(path: Path) -> Extracted:
    """Read an Excel workbook: a page per sheet. Formulas give their last saved value."""
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ExtractionError(
            f"cannot read {path.name!r}: Excel files need pip install 'fifty-rag[excel]'",
            context={"file": path.name},
        ) from exc
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        pages = []
        for sheet in workbook.worksheets:
            sheet.reset_dimensions()  # some programs save a wrong sheet size
            table = _table(sheet.iter_rows(values_only=True))
            pages.append(f"# {_one_line(sheet.title)}\n\n{table}" if table else "")
    finally:
        workbook.close()
    return Extracted(pages, markdown=True)


def _flatten(value: Any, name: str = "", *, in_list: bool = False) -> list[str]:
    if isinstance(value, dict):
        return [
            line
            for k, v in value.items()
            for line in _flatten(v, f"{name}.{k}" if name else k, in_list=in_list)
        ]
    if isinstance(value, list):
        if not any(isinstance(v, dict | list) for v in value):
            value = ", ".join(str(v) for v in value if v is not None)
        else:
            # No gap inside an item, so that each item of the outer list stays in one piece.
            gap = [] if in_list else [""]
            return [line for v in value for line in [*_flatten(v, name, in_list=True), *gap]]
    if value is None or value == "":
        return []
    return [f"{name}: {value}" if name else str(value)]


def read_json(path: Path) -> Extracted:
    """Read JSON as ``path.to.key: value`` lines, with a gap between the items of a list."""
    return Extracted(["\n".join(_flatten(json.loads(decode(path.read_bytes(), path.name))))])


def read_jsonl(path: Path) -> Extracted:
    """Read a file with one JSON value per line."""
    lines = decode(path.read_bytes(), path.name).split("\n")
    records = ["\n".join(_flatten(json.loads(line))) for line in lines if line.strip()]
    return Extracted(["\n\n".join(records)])


# --- Mail -----------------------------------------------------------------------------------


def read_eml(path: Path) -> Extracted:
    """Read a saved email: sender, recipients, date, subject and body. Not its attachments."""
    message = message_from_bytes(path.read_bytes(), policy=policy.default)
    headers = [f"{name}: {message[name]}" for name in ("From", "To", "Cc", "Date") if message[name]]
    subject = _one_line(message["Subject"] or "") or None
    part = message.get_body(preferencelist=("plain", "html"))
    body = part.get_content() if part is not None else ""
    is_html = part is not None and part.get_content_subtype() == "html"
    if is_html:
        body = html_to_markdown(body)[0]
    if not (headers or subject or body.strip()):
        raise ExtractionError(f"{path.name!r} is not an email", context={"file": path.name})
    text = "\n".join([*headers, f"Subject: {subject}" if subject else "", "", body])
    return Extracted([text], markdown=is_html, title=subject)


READERS: Final[dict[str, Callable[[Path], Extracted]]] = {
    "csv": read_csv,
    "eml": read_eml,
    "epub": read_epub,
    "html": read_html,
    "json": read_json,
    "jsonl": read_jsonl,
    "odt": read_odt,
    "pptx": read_pptx,
    "xlsx": read_xlsx,
}
"""Reader of each format in this module."""

__all__ = ["READERS", "Extracted", "decode", "html_to_markdown"]
