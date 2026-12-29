"""Find section boundaries in extracted text, by the wording of heading lines.

PDF and DOCX extraction loses font information, so a heading is recognized as a short line
that starts with a section marker:

* English: ``Article``, ``Section``, ``Clause``, ``Chapter``, ``Appendix``, ``Schedule``,
  or decimal numbering such as ``2.`` and ``2.1``.
* Arabic: ``المادة``, ``الفصل``, ``القسم``, ``البند``, ``الملحق``, with an optional number in
  Arabic-Indic or Western digits.

A page without a marker comes back as one segment with an empty heading path. Markdown has
real headings and uses :func:`detect_markdown_segments` instead.
"""

from __future__ import annotations

import re

# A heading line is short — long lines are prose, not headings. This guards the
# bare-number and keyword matchers against false positives like a paragraph that
# happens to begin "Section eight of the report covers…".
_MAX_HEADING_LINE_CHARS = 80

# English keyword markers: "Article 5", "Section 2", "Clause 3.1", "Chapter I",
# "Appendix A", "Schedule 2". The number/label is captured for the heading path.
_EN_KEYWORD_RE = re.compile(
    r"^\s*(Article|Section|Clause|Chapter|Appendix|Schedule)\b[\s.:)\-]*([\w().\-]+)?",
    re.IGNORECASE,
)

# Bare decimal numbering at the start of a line: "1.", "1.1", "1.2.3" optionally
# followed by a title. Requires a trailing dot OR a sub-level so a lone "5" in
# prose is not mistaken for a heading. Group 1 is the number; group 2 is any
# inline title text after it (used to disambiguate a true section heading like
# "3.5 Reimbursement Limits" from a bare numeric content line like "3.5").
_EN_DECIMAL_RE = re.compile(r"^\s*(\d+(?:\.\d+)*\.?)(?:\s+(\S.*))?$")

# Arabic keyword markers with optional bracketed/plain number (Arabic-Indic or
# Western digits). ٠-٩ are Arabic-Indic 0-9. The keyword is anchored with a
# trailing boundary — whitespace, a digit/bracket, or end of line — so a LONGER
# word that merely extends the keyword (e.g. "المادةُ" with a diacritic, or
# "المادةخ" with a trailing letter) is NOT a false positive. (Arabic has no ASCII
# word boundary, so we assert the next char is not an Arabic letter rather than \b.)
_AR_KEYWORD_RE = re.compile(
    r"^\s*(المادة|الفصل|القسم|البند|الملحق)(?=\s|\(|[\d٠-٩]|$)\s*"
    r"(?:\(?\s*([\d٠-٩]+)\s*\)?)?"
)


def _is_bare_number_line(line: str) -> bool:
    """True when ``line`` is a title-less decimal/number line (e.g. ``"3.5"``, ``"7.2"``).

    Used to detect a numeric *content* context (a column/run of bare values) so a
    bare decimal is not mistaken for a section heading. A trailing-dot form like
    ``"1."`` is a recognized section-number style, so it does NOT count as a bare
    numeric value line.
    """
    stripped = line.strip()
    if not stripped:
        return False
    dec = _EN_DECIMAL_RE.match(stripped)
    if dec is None:
        return False
    number, title = dec.group(1), dec.group(2)
    return title is None and not number.endswith(".")


def _heading_from_line(line: str, *, next_line: str | None = None) -> str | None:
    """Return a normalized heading label for ``line``, or ``None`` if not a heading.

    The label is the marker keyword plus its number/identifier (e.g. ``"Article 5"``,
    ``"المادة 7"``, ``"3.1"``) — enough to cite the section, never the whole line of
    body text. Only short lines are considered (see ``_MAX_HEADING_LINE_CHARS``).

    ``next_line`` is the following page line (if any); it is consulted ONLY to
    disambiguate a bare decimal line (no trailing dot, no inline title): a bare
    ``"3.5"`` is a heading only when it actually introduces a section, i.e. the
    next line is non-empty prose rather than another bare numeric value (a column
    of figures). This stops stray numeric content lines from over-segmenting while
    keeping genuine ``N.``/``N.N`` section numbers and titled forms
    (``"3.5 Reimbursement Limits"``) detected.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > _MAX_HEADING_LINE_CHARS:
        return None

    ar = _AR_KEYWORD_RE.match(stripped)
    if ar:
        keyword, number = ar.group(1), ar.group(2)
        return f"{keyword} {number}".strip() if number else keyword

    en = _EN_KEYWORD_RE.match(stripped)
    if en:
        keyword, number = en.group(1), en.group(2)
        label = keyword.capitalize()
        return f"{label} {number}".strip() if number else label

    dec = _EN_DECIMAL_RE.match(stripped)
    if dec:
        number, title = dec.group(1), dec.group(2)
        # Trailing-dot ("1.") or titled ("3.5 Scope") forms are confident headings.
        if number.endswith(".") or title is not None:
            return number.rstrip(".")
        # Bare "N.N" with no title: a heading only if it introduces a section
        # (next line is prose), NOT when it sits among bare numeric values.
        if next_line is not None and next_line.strip() and not _is_bare_number_line(next_line):
            return number.rstrip(".")
        return None

    return None


def detect_segments(page_text: str) -> list[tuple[tuple[str, ...], str]]:
    """Split a page into ``(heading_path, segment_text)`` pairs by section markers.

    Walks the page line by line. A line recognized as a heading (see
    :func:`_heading_from_line`) opens a new segment; the heading line and all
    following body lines up to the next heading form that segment's text. Text
    before the first heading (a preamble) becomes a leading segment with an empty
    heading path.

    :param page_text: one page's normalized text (newlines preserved).
    :returns: ordered ``(heading_path, segment_text)`` pairs. If no heading is
        found anywhere on the page, a single ``((), page_text)`` pair is returned
        (the honest "no section detected" case). Empty/whitespace-only segments
        are dropped. ``heading_path`` is a one-element tuple of the detected
        heading label, or ``()`` for the preamble / no-marker case.
    """
    lines = page_text.split("\n")
    segments: list[tuple[tuple[str, ...], list[str]]] = []
    current_heading: tuple[str, ...] = ()
    current_lines: list[str] = []
    found_any = False

    for i, line in enumerate(lines):
        next_line = lines[i + 1] if i + 1 < len(lines) else None
        heading = _heading_from_line(line, next_line=next_line)
        if heading is not None:
            # Flush the in-progress segment before opening the new section.
            if current_lines:
                segments.append((current_heading, current_lines))
            current_heading = (heading,)
            current_lines = [line]
            found_any = True
        else:
            current_lines.append(line)

    if current_lines:
        segments.append((current_heading, current_lines))

    if not found_any:
        # No marker anywhere — treat the whole page as one undetected segment.
        whole = page_text.strip()
        return [((), whole)] if whole else []

    result: list[tuple[tuple[str, ...], str]] = []
    for heading_path, body_lines in segments:
        text = "\n".join(body_lines).strip()
        if text:
            result.append((heading_path, text))
    return result


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+)?$")
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")


def detect_markdown_segments(page_text: str) -> list[tuple[tuple[str, ...], str]]:
    """Split Markdown at its ``#`` headings into ``(heading_path, text)`` pairs.

    The path holds every enclosing heading, such as ``("Setup", "Linux")``. Lines inside
    fenced code blocks are not headings. A heading with nothing under it before the next
    one is dropped; it still appears in the paths below it.
    """
    result: list[tuple[tuple[str, ...], str]] = []
    path: list[tuple[int, str]] = []
    lines: list[str] = []
    has_body = False
    fence: str | None = None

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text and has_body:
            result.append((tuple(title for _, title in path), text))

    for line in page_text.split("\n"):
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match:
            marks, info = fence_match.groups()
            if fence is None:
                fence = marks
            elif marks[0] == fence[0] and len(marks) >= len(fence) and not info.strip():
                fence = None
        heading = _MD_HEADING_RE.match(line) if fence is None and not fence_match else None
        if heading is None:
            lines.append(line)
            has_body = has_body or bool(line.strip())
            continue
        flush()
        level = len(heading.group(1))
        path = [entry for entry in path if entry[0] < level]
        path.append((level, heading.group(2)))
        lines = [line]
        has_body = False
    flush()
    if not result and page_text.strip():
        return [((), page_text.strip())]
    return result


__all__ = ["detect_markdown_segments", "detect_segments"]
