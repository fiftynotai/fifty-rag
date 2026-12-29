"""``detect_lang``: a small Arabic-or-English check for bilingual collections.

Pass it as ``lang_detector`` to search only the documents in the query's language. Any
function from text to a language code (or ``None`` for "all languages") works instead.
"""

from __future__ import annotations

from typing import Final

# Inclusive (low, high) codepoint bounds of the Arabic-script Unicode blocks.
_ARABIC_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)


def _is_arabic_char(ch: str) -> bool:
    """Return ``True`` if ``ch`` falls in any Arabic-script Unicode block."""
    code = ord(ch)
    return any(low <= code <= high for low, high in _ARABIC_RANGES)


def detect_lang(text: str) -> str:
    """Return ``"ar"`` if ``text`` has any Arabic-script character, else ``"en"``."""
    return "ar" if any(_is_arabic_char(ch) for ch in text) else "en"


__all__ = ["detect_lang"]
