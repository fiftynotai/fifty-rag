"""Normalize extracted text without losing its structure or damaging right-to-left scripts.

Unicode is normalized to NFC, line endings become ``\\n``, runs of spaces collapse to one, and
three or more newlines become a paragraph break. Line and paragraph breaks are kept because the
chunker uses them to find headings. Characters are never reordered or reshaped, so Arabic and
other right-to-left text is stored exactly as written.
"""

from __future__ import annotations

import re
import unicodedata

# Collapse runs of *horizontal* whitespace (spaces, tabs, and any non-newline
# Unicode separator such as NBSP) within a line to a single ASCII space. The
# negative-lookahead-free approach: match horizontal whitespace explicitly so we
# never consume a newline. ``[^\S\n]`` = "whitespace that is not a newline".
_HORIZONTAL_WS_RUN_RE = re.compile(r"[^\S\n]+")
# Trailing horizontal whitespace at the end of each line (before the newline).
_TRAILING_WS_RE = re.compile(r"[^\S\n]+$", re.MULTILINE)
# Three or more newlines (a "big" gap) → exactly two (one paragraph break). A
# single newline (soft line break) and a double newline (paragraph break) are
# both preserved. Horizontal whitespace between the newlines is tolerated because
# trailing/intra-line collapse runs first.
_PARAGRAPH_BREAK_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Return ``text`` NFC-normalized, structure-preserving, ends stripped.

    Line breaks and paragraph breaks are preserved; only intra-line whitespace
    runs are collapsed to a single space and trailing per-line spaces trimmed.
    Arabic (and all other) non-whitespace codepoints are preserved untouched.
    The result is idempotent: ``normalize_text(x) == normalize_text(normalize_text(x))``.
    """
    nfc = unicodedata.normalize("NFC", text)
    # 1. Unify line endings to "\n" so subsequent newline logic is simple.
    unified = nfc.replace("\r\n", "\n").replace("\r", "\n")
    # 2. Collapse runs of horizontal whitespace within lines to one space.
    collapsed = _HORIZONTAL_WS_RUN_RE.sub(" ", unified)
    # 3. Trim trailing horizontal whitespace on each line.
    trimmed = _TRAILING_WS_RE.sub("", collapsed)
    # 4. Collapse 3+ consecutive newlines to a single paragraph break (two).
    paragraphs = _PARAGRAPH_BREAK_RE.sub("\n\n", trimmed)
    # 5. Strip leading/trailing whitespace from the whole string.
    return paragraphs.strip()


__all__ = ["normalize_text"]
