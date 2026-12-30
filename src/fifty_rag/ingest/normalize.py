"""Normalize extracted text without losing its structure or damaging right-to-left scripts.

Unicode is normalized to NFC, line endings become ``\\n``, runs of spaces collapse to one, and
three or more newlines become a paragraph break. Line and paragraph breaks are kept because the
chunker uses them to find headings. Characters are never reordered or reshaped, so Arabic and
other right-to-left text is stored exactly as written.
"""

from __future__ import annotations

import re
import textwrap
import unicodedata

from fifty_rag._markdown import fenced_lines

# Whitespace other than a newline: spaces, tabs, no-break spaces and so on.
_SPACES_RE = re.compile(r"[^\S\n]+")


def normalize_text(text: str, *, keep_layout: bool = False) -> str:
    """Return ``text`` with clean spacing and Unicode, and its line breaks kept.

    With ``keep_layout``, indentation that not all lines share is kept, and fenced code is left as it is. Use it for
    formats where spacing was typed by someone, not guessed from positions on a page.
    Applying the function again changes nothing.
    """
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    fenced = fenced_lines(lines) if keep_layout else [False] * len(lines)
    result: list[str] = []
    for line, is_code in zip(lines, fenced, strict=True):
        if is_code:
            result.append(line.rstrip())
            continue
        clean = _SPACES_RE.sub(" ", line).rstrip()
        if keep_layout and clean:
            clean = line[: len(line) - len(line.lstrip())] + clean.lstrip()
        if clean or result[-1:] != [""]:
            result.append(clean)
    joined = "\n".join(result)
    return textwrap.dedent(joined).strip("\n") if keep_layout else joined.strip()


__all__ = ["normalize_text"]
