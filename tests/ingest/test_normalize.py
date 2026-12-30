"""Normalization keeps structure and right-to-left text intact."""

from __future__ import annotations

import unicodedata

from fifty_rag.ingest.normalize import normalize_text


def test_collapses_intra_line_whitespace_runs() -> None:
    """Runs of spaces/tabs WITHIN a line fold to a single space."""
    assert normalize_text("a   b\t\tc") == "a b c"


def test_preserves_single_line_breaks() -> None:
    """A single newline (soft line break) survives — it is NOT flattened."""
    assert normalize_text("line one\nline two") == "line one\nline two"


def test_preserves_paragraph_breaks() -> None:
    """A blank line (paragraph break) survives as exactly one blank line."""
    assert normalize_text("para one\n\npara two") == "para one\n\npara two"


def test_collapses_three_or_more_newlines_to_paragraph_break() -> None:
    """Three+ consecutive newlines collapse to exactly two (one paragraph break)."""
    assert normalize_text("a\n\n\n\nb") == "a\n\nb"


def test_normalizes_crlf_and_lone_cr_to_lf() -> None:
    """Windows (\\r\\n) and old-Mac (\\r) line endings become \\n."""
    assert normalize_text("a\r\nb\rc") == "a\nb\nc"


def test_trims_trailing_spaces_per_line() -> None:
    """Trailing horizontal whitespace on each line is removed; the break stays."""
    assert normalize_text("a   \nb\t\n") == "a\nb"


def test_strips_leading_and_trailing_whitespace() -> None:
    assert normalize_text("   hello world   ") == "hello world"


def test_strips_surrounding_blank_lines() -> None:
    """Leading/trailing blank lines are stripped from the whole string."""
    assert normalize_text("\n\nhello\n\n") == "hello"


def test_nfc_normalizes_combining_sequences() -> None:
    # "e" + combining acute -> single precomposed "é" under NFC.
    decomposed = "é"
    out = normalize_text(decomposed)
    assert out == "é"
    assert unicodedata.is_normalized("NFC", out)


def test_idempotent() -> None:
    text = "  café   السلام  \n\n\n more  text \r\n here  "
    once = normalize_text(text)
    assert once == normalize_text(once)


def test_arabic_codepoints_preserved_no_reshaping() -> None:
    """Arabic logical codepoints survive untouched — no bidi reorder, no reshape."""
    arabic = "السلام عليكم"
    out = normalize_text(arabic)
    assert "�" not in out
    # Same non-whitespace codepoints, same logical order.
    assert out.replace(" ", "") == arabic.replace(" ", "")


def test_arabic_round_trips_across_lines() -> None:
    """Arabic across line breaks keeps every codepoint and the structure."""
    arabic = "المادة 1\nالموظف يلتزم بالنظام\n\nالمادة 2"
    out = normalize_text(arabic)
    assert "�" not in out
    assert out == arabic  # already-clean structured Arabic survives verbatim
    for ch in set(arabic) - {" ", "\n"}:
        assert ch in out


def test_does_not_drop_arabic_characters() -> None:
    arabic = "سياسة الموارد البشرية"
    out = normalize_text(arabic)
    for ch in set(arabic) - {" "}:
        assert ch in out


def test_keep_layout_keeps_indentation_and_code() -> None:
    text = "- a   b\n    - c\n\n\n\n```\nx   = 1\n\n\n\n    y\n```\nend  "
    out = normalize_text(text, keep_layout=True)
    assert out == "- a b\n    - c\n\n```\nx   = 1\n\n\n\n    y\n```\nend"
    assert normalize_text(out, keep_layout=True) == out
    assert normalize_text("    a\n      b", keep_layout=True) == "a\n  b"
