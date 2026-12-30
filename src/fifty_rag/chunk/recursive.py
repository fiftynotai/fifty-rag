"""Split text that is too large for one chunk, at the strongest natural boundary available.

Boundaries, strongest first: paragraph, line, sentence, clause, word, and finally a hard cut.
A finer one is used only for a part that is too large by itself. Fenced code and tables stay
whole when they fit. Every piece is an exact slice of the text, so line breaks and indentation
survive; a piece that starts inside a Markdown table gets the table's header on top.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final

from fifty_rag._markdown import fenced_lines

SizeFn = Callable[[str], int]
Span = tuple[int, int]

PARAGRAPH: Final = re.compile(r"\n(?:[^\S\n]*\n)+")
LINE: Final = re.compile(r"\n")
# Latin marks end a sentence only before a space, so "3.5" and "v1.2" stay whole.
SENTENCE: Final = re.compile(
    r"(?:[.!?…]+[\"'”’)\]]*(?=\s)|[؟؛。！？]+[\"'”’)\]]*)\s*"  # noqa: RUF001
)
CLAUSE: Final = re.compile(r"[,;:]\s+|[،、，；]\s*")  # noqa: RUF001
WORD: Final = re.compile(r"\s+")
LEVELS: Final = (PARAGRAPH, LINE, SENTENCE, CLAUSE, WORD)

_TABLE_RULE_RE: Final = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")


@dataclass(frozen=True)
class Block:
    """A stretch of code or table rows. ``body`` is where a table's first data row starts."""

    start: int
    end: int
    body: int | None = None


def trim(text: str) -> str:
    """Drop blank lines around ``text`` but keep the first line's indentation."""
    return re.sub(r"\A(?:[^\S\n]*\n)+", "", text).rstrip()


def find_blocks(text: str) -> list[Block]:
    """Find fenced code and tables: two or more lines in a row with ``|`` in them."""
    lines = text.split("\n")
    fenced = fenced_lines(lines)
    kinds = [
        "code" if f else "table" if "|" in line else ""
        for f, line in zip(fenced, lines, strict=True)
    ]
    starts = [0]
    for line in lines:
        starts.append(min(starts[-1] + len(line) + 1, len(text)))
    blocks = []
    first = 0
    for i in range(1, len(lines) + 1):
        if i < len(lines) and kinds[i] == kinds[first]:
            continue
        if kinds[first] == "code" or (kinds[first] == "table" and i - first > 1):
            has_header = kinds[first] == "table" and _TABLE_RULE_RE.match(lines[first + 1])
            blocks.append(
                Block(starts[first], starts[i], starts[first + 2] if has_header else None)
            )
        first = i
    return blocks


def break_up(
    text: str, span: Span, levels: Sequence[re.Pattern[str]], fits: Callable[[str], bool]
) -> Iterator[Span]:
    """Yield the parts of a span that ``fits`` accepts, using finer ``levels`` as needed.

    A part that no level makes small enough is yielded as it is.
    """
    start, end = span
    if start >= end:
        return
    if not levels or fits(trim(text[start:end])):
        yield span
        return
    for match in levels[0].finditer(text, start, end):
        if match.end() > start:
            yield from break_up(text, (start, match.end()), levels[1:], fits)
            start = match.end()
    yield from break_up(text, (start, end), levels[1:], fits)


def _largest(low: int, high: int, fits: Callable[[int], bool]) -> int:
    """Return the largest number in ``[low, high]`` that fits, or ``low`` if none does."""
    step = 1
    while low + step <= high and fits(low + step):
        low += step
        step *= 2
    high = min(high, low + step - 1)
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low


def _fits_cut(text: str, limit: int, size_fn: SizeFn, length: int) -> bool:
    return size_fn(trim(text[:length])) <= limit


def _hard_cut(text: str, span: Span, limit: int, size_fn: SizeFn) -> Iterator[Span]:
    start, end = span
    while start < end:
        rest = text[start:end]
        cut = start + _largest(1, len(rest), partial(_fits_cut, rest, limit, size_fn))
        yield start, cut
        start = cut


def _overlap_start(text: str, span: Span, limit: int, size_fn: SizeFn, *, by_line: bool) -> int:
    """Return where to start so that the text up to the span's end is repeated, up to ``limit``."""
    start, end = span
    length = _largest(0, end - start, lambda n: size_fn(text[end - n : end].strip()) <= limit)
    begin = end - length
    if begin == start:
        return begin
    if by_line:  # half a table row or line of code says something else than the whole
        return begin if text[begin - 1] == "\n" else (text.find("\n", begin, end) + 1 or end)
    if text[begin - 1].isspace():
        return begin
    space = WORD.search(text, begin, end)
    return space.end() if space and space.end() < end else begin


def recursive_split(
    text: str,
    *,
    target_chars: int,
    max_chars: int,
    overlap_chars: int,
    size_fn: SizeFn = len,
    levels: Sequence[re.Pattern[str]] = LEVELS,
) -> list[str]:
    """Split ``text`` into pieces of about ``target_chars``, none larger than ``max_chars``.

    Text within ``max_chars`` comes back whole. Otherwise each piece starts with up to
    ``overlap_chars`` from the end of the one before it, so that nothing is lost at the cut.
    ``levels`` are the boundaries to use, strongest first. Without :data:`LINE` among them,
    code and tables get no special treatment.
    """
    whole = trim(text)
    if not whole or size_fn(whole) <= max_chars:
        return [whole] if whole else []
    text = whole
    budget = max(1, target_chars - overlap_chars - (1 if overlap_chars else 0))

    def fits(part: str) -> bool:
        return size_fn(part) <= budget

    def atoms() -> Iterator[Span]:
        position = 0
        for block in [*blocks, Block(len(text), len(text))]:
            yield from break_up(text, (position, block.start), levels, fits)
            if block.start < block.end:
                span = (block.start, block.end)
                if size_fn(trim(text[slice(*span)])) <= max_chars:
                    kept_whole.add(span)
                    yield span
                else:
                    yield from break_up(text, span, LEVELS[1:], fits)
            position = block.end

    blocks = find_blocks(text) if LINE in levels else []
    kept_whole: set[Span] = set()
    bodies: list[Span] = []
    for atom in atoms():
        if bodies and fits(trim(text[bodies[-1][0] : atom[1]])):
            bodies[-1] = (bodies[-1][0], atom[1])
        elif atom in kept_whole or fits(trim(text[slice(*atom)])):
            bodies.append(atom)
        else:
            bodies.extend(_hard_cut(text, atom, budget, size_fn))

    pieces = []
    for i, (start, end) in enumerate(bodies):
        piece = text[start:end]
        block = next((b for b in blocks if b.start < start < b.end), None)
        if block is not None and block.body is not None and start >= block.body:
            piece = text[block.start : block.body] + piece
        elif i and overlap_chars:
            begin = _overlap_start(
                text, bodies[i - 1], overlap_chars, size_fn, by_line=block is not None
            )
            piece = text[begin:end]
        piece = trim(piece)
        # A table header, or a size_fn that does not add up exactly, may make it too large.
        pieces.append(piece if size_fn(piece) <= max_chars else trim(text[start:end]))
    return [piece for piece in pieces if piece]


__all__ = ["recursive_split"]
