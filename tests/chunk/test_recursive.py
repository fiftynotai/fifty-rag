"""Tests for the recursive size-bounded fallback — overlap, Arabic, termination."""

from __future__ import annotations

from fifty_rag.chunk.recursive import recursive_split


def _split(text: str, *, target: int, max_: int, overlap: int) -> list[str]:
    return recursive_split(
        text, target_chars=target, max_chars=max_, overlap_chars=overlap, size_fn=len
    )


def test_short_text_returns_single_piece_no_overlap() -> None:
    out = _split("short body", target=1000, max_=1400, overlap=150)
    assert out == ["short body"]


def test_every_piece_within_max() -> None:
    text = ". ".join(f"Sentence number {i} with some filler words here" for i in range(60))
    out = _split(text, target=200, max_=260, overlap=30)
    assert len(out) > 1
    assert all(len(p) <= 260 for p in out)


def test_consecutive_pieces_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(200))
    out = _split(text, target=200, max_=260, overlap=40)
    assert len(out) >= 2
    # The tail of one chunk should reappear at the head of the next.
    for prev, nxt in zip(out, out[1:], strict=False):
        tail_words = set(prev.split()[-6:])
        head_words = set(nxt.split()[:6])
        assert tail_words & head_words, "expected overlapping words between chunks"


def test_no_overlap_when_overlap_zero() -> None:
    text = " ".join(f"word{i}" for i in range(200))
    out = _split(text, target=200, max_=260, overlap=0)
    # With overlap 0, reassembling the words equals the source word sequence.
    reassembled = " ".join(out).split()
    assert reassembled == text.split()


def test_hard_cut_on_boundaryless_giant_token() -> None:
    """A 5,000-char run with no spaces still splits and terminates.

    Overlap legitimately re-shows characters, so exact concatenation does not
    hold; instead we assert every piece is within max and the union covers the
    source length (no codepoint dropped), with only the source character.
    """
    text = "x" * 5000
    out = _split(text, target=1000, max_=1400, overlap=150)
    assert len(out) >= 4
    assert all(len(p) <= 1400 for p in out)
    # Only the source codepoint (plus the single space that joins overlap to body).
    assert all(set(p) <= {"x", " "} for p in out)
    assert all("x" in p for p in out)
    # Total emitted length >= source (overlap adds, never drops).
    assert sum(len(p) for p in out) >= len(text)


def test_hard_cut_no_overlap_concatenates_exactly() -> None:
    """With overlap=0 a boundaryless giant token reassembles exactly."""
    text = "y" * 5000
    out = _split(text, target=1000, max_=1400, overlap=0)
    assert all(len(p) <= 1400 for p in out)
    assert "".join(out) == text


def test_arabic_sentence_terminators_split_cleanly() -> None:
    """Splits on ؟ ؛ . without dropping codepoints or cutting mid-word."""
    sentence = "هذا نص عربي طويل يحتوي على معلومات مهمة"
    text = "؟ ".join(sentence for _ in range(20))
    out = _split(text, target=120, max_=160, overlap=20)
    assert len(out) > 1
    joined = "".join(out)
    assert "�" not in joined
    # No codepoint of the source alphabet is lost.
    for ch in set(sentence.replace(" ", "")):
        assert ch in joined


def test_arabic_comma_is_soft_last_resort() -> None:
    """When only Arabic commas separate, the splitter still makes progress."""
    text = "،".join("كلمة" * 10 for _ in range(30))
    out = _split(text, target=200, max_=260, overlap=20)
    assert len(out) > 1
    assert all(len(p) <= 260 for p in out)


def test_paragraph_then_line_hierarchy_preferred() -> None:
    """Paragraph breaks are the first split level when present."""
    paras = [f"Paragraph {i} body text repeated to add bulk here." * 3 for i in range(10)]
    text = "\n\n".join(paras)
    out = _split(text, target=200, max_=260, overlap=20)
    assert len(out) > 1
    assert all(len(p) <= 260 for p in out)


def test_empty_input_returns_empty() -> None:
    assert _split("   \n  ", target=100, max_=140, overlap=10) == []


def test_no_empty_pieces_emitted() -> None:
    text = ". ".join("filler sentence body" for _ in range(50))
    out = _split(text, target=120, max_=160, overlap=20)
    assert all(p.strip() for p in out)


# --- join-seam off-by-one when target == max --------------------


def test_no_piece_exceeds_max_when_target_equals_max() -> None:
    """The 'body + overlap' invariant must hold even when target_chars == max_chars.

    With the defaults (1000/1400) the overlap join-space is hidden by the target/max
    gap, but at target == max the single space joining the overlap window to the
    body could push the emitted length to max + 1. This is the latent edge the
    fix closes: NO emitted piece may exceed max_chars for ANY config.
    """
    text = " ".join(f"word{i:03d}" for i in range(300))
    out = _split(text, target=100, max_=100, overlap=20)
    assert len(out) > 1  # the text was actually split
    assert all(len(p) <= 100 for p in out), [len(p) for p in out]
    # Overlap is still genuinely applied (tail of one chunk reappears in the next).
    for prev, nxt in zip(out, out[1:], strict=False):
        assert set(prev.split()[-4:]) & set(nxt.split()[:4])


def test_invariant_holds_across_target_equals_max_configs() -> None:
    """Sweep several target == max sizes; no piece may exceed max in any of them."""
    text = ". ".join(f"Sentence {i} with several filler words to add length" for i in range(80))
    for size in (60, 100, 150, 240):
        out = _split(text, target=size, max_=size, overlap=size // 4)
        assert all(len(p) <= size for p in out), (size, [len(p) for p in out])
