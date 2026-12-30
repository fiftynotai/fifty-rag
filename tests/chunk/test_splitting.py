"""Line breaks, code, tables and sentences survive splitting."""

from __future__ import annotations

import random

import pytest

from fifty_rag import ChunkConfig, DocumentMetadata, chunk_document, ingest_text
from fifty_rag.chunk import recursive_split
from fifty_rag.ingest.formats import html_to_markdown

CODE = "```python\ndef pay(order):\n    if order.open:\n        # settle it\n        order.close()\n```"


def _split(text: str, target: int, max_: int | None = None, overlap: int = 0) -> list[str]:
    return recursive_split(
        text, target_chars=target, max_chars=max_ or target, overlap_chars=overlap
    )


def _chunks(text: str, ext: str = "md", **sizes: int) -> list[str]:
    doc = ingest_text(text, DocumentMetadata(doc_id="d"), ext=ext)  # type: ignore[arg-type]
    return [c.text for c in chunk_document(doc, ChunkConfig(**sizes))]


def test_line_breaks_are_kept() -> None:
    text = "\n".join(f"- item {i}" for i in range(40))
    pieces = _split(text, 100)
    assert "\n".join(pieces) == text


def test_long_paragraph_is_cut_between_sentences_not_inside_words() -> None:
    sentences = [f"This is sentence number {i} of a long paragraph." for i in range(60)]
    text = "Short one.\n\n" + " ".join(sentences)
    pieces = _split(text, 300)
    assert all(piece.endswith(".") for piece in pieces)
    assert " ".join(pieces).split() == text.split()


def test_question_marks_end_sentences_but_decimals_do_not() -> None:
    pieces = _split("Is it 3.5 percent? " * 20, 40)
    assert set(pieces) == {"Is it 3.5 percent? Is it 3.5 percent?"}


def test_code_stays_whole_and_keeps_its_indentation() -> None:
    text = "# A\n\n" + "Some words here. " * 8 + f"\n\n{CODE}\n\n" + "More words here. " * 8
    chunks = _chunks(text, target_chars=120, max_chars=200, overlap_chars=0)
    assert len(chunks) > 2
    assert any(CODE in chunk for chunk in chunks)


def test_long_code_is_cut_between_lines() -> None:
    lines = [f"    value_{i} = compute({i}, other={i})" for i in range(50)]
    pieces = _split("```\n" + "\n".join(lines) + "\n```", 200, 250, 60)
    assert all(line in lines or line == "```" for piece in pieces for line in piece.split("\n"))


def test_table_header_is_repeated() -> None:
    head = "| name | price |\n| --- | --- |"
    rows = [f"| product {i} | {i} |" for i in range(60)]
    pieces = _split("Prices.\n\n" + "\n".join([head, *rows]), 300, 400, 50)
    assert len(pieces) > 3
    assert all(piece.count(head) == 1 for piece in pieces if "product" in piece)
    assert [line for p in pieces for line in p.split("\n") if "product" in line] == rows


def test_overlap_in_rows_is_whole_rows() -> None:
    rows = [f"name: product {i} | price: {i}" for i in range(60)]
    pieces = _split("\n".join(rows), 300, 400, 80)
    assert all(line in rows for piece in pieces for line in piece.split("\n"))
    assert pieces[0].split("\n")[-1] in pieces[1]


def test_html_code_keeps_its_lines_and_is_not_a_heading() -> None:
    text, _ = html_to_markdown("<h1>Use</h1><pre>if a:\n    # Note\n    b()</pre><p>End</p>")
    (chunk,) = _chunks(text)
    assert "```\nif a:\n    # Note\n    b()\n```" in chunk


@pytest.mark.parametrize("seed", range(200))
def test_nothing_is_lost_and_nothing_is_too_large(seed: int) -> None:
    rng = random.Random(seed)
    parts = [
        "word",
        "a, b; c",
        "End. ",
        "سؤال؟",
        "\n",
        "\n\n",
        "```\n",
        "x | y\n",
        "| - | - |\n",
        "    in",
        "z" * 90,
        " ",
    ]
    text = "".join(rng.choice(parts) + rng.choice(["", " "]) for _ in range(rng.randint(1, 200)))
    target = rng.randint(10, 200)
    max_ = target + rng.randint(0, 100)
    pieces = _split(text, target, max_)
    assert all(0 < len(piece) <= max_ for piece in pieces)
    if "| - | - |" not in text:  # a repeated table header adds text
        assert "".join("".join(pieces).split()) == "".join(text.split())
    overlapping = _split(text, target, max_, rng.randint(0, target - 1))
    assert all(0 < len(piece) <= max_ for piece in overlapping)
