"""Split text that is too large for one chunk, at the strongest natural boundary available.

Boundaries, strongest first: paragraph, line, sentence (including Arabic ``؟`` and ``؛``),
Arabic comma, word, and finally a hard cut. Pieces are packed up to a target size, then each
one is prefixed with the end of the previous piece so context is not lost at the cut.
"""

from __future__ import annotations

from collections.abc import Callable

# Separator hierarchy, strongest first. Each entry is (separator, keep_with_left)
# where keep_with_left means the separator stays attached to the piece before it
# (sentence terminators belong to the sentence they end). Paragraph/line/word
# separators are dropped from the joined output's seams but rejoined with a single
# instance so the text stays readable.
_PARAGRAPH = "\n\n"
_LINE = "\n"
# Sentence terminators: ASCII ., !  + Arabic ؟ (question) ؛ (semicolon) and … .
_SENTENCE_TERMINATORS = (".", "!", "؟", "؛", "…")
# Soft last-resort sentence boundary: the Arabic comma.
_SOFT_TERMINATOR = "،"
_SPACE = " "


def _split_on_terminators(text: str, terminators: tuple[str, ...]) -> list[str]:
    """Split ``text`` into pieces, KEEPING each terminator attached to its left piece.

    Walks once; a piece ends right after any terminator char. Trailing whitespace
    after a terminator is folded onto the boundary so the next piece starts clean.
    """
    pieces: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] in terminators:
            # Include the terminator (and any immediately following spaces) here.
            end = i + 1
            while end < n and text[end] == " ":
                end += 1
            pieces.append(text[start:end])
            start = end
            i = end
        else:
            i += 1
    if start < n:
        pieces.append(text[start:])
    return [p for p in pieces if p]


def _atomic_pieces(text: str) -> list[str]:
    """Break ``text`` into the finest natural pieces for greedy packing.

    Order of preference reflects the separator hierarchy; we pick the strongest
    separator actually present so packing respects natural boundaries. If none is
    present we fall back to words, then (handled by the caller) a hard char cut.
    """
    if _PARAGRAPH in text:
        return [p for p in text.split(_PARAGRAPH) if p.strip()]
    if _LINE in text:
        return [p for p in text.split(_LINE) if p.strip()]
    sentences = _split_on_terminators(text, _SENTENCE_TERMINATORS)
    if len(sentences) > 1:
        return sentences
    soft = _split_on_terminators(text, (_SOFT_TERMINATOR,))
    if len(soft) > 1:
        return soft
    if _SPACE in text.strip():
        return [w for w in text.split(_SPACE) if w]
    return [text]


def _hard_cut(text: str, max_chars: int, size_fn: Callable[[str], int]) -> list[str]:
    """Last-resort fixed-width cut for an atom that is itself larger than max.

    Cuts on codepoint count (slicing a ``str`` never splits a codepoint). Used
    only when a single boundary-free atom (e.g. a 5,000-char run with no spaces)
    exceeds ``max_chars`` — guarantees termination.
    """
    if size_fn(text) <= max_chars:
        return [text]
    out: list[str] = []
    # Binary-grow the slice length to honor size_fn (which may not equal len).
    i = 0
    n = len(text)
    while i < n:
        lo, hi = 1, n - i
        # Find the largest slice length whose size_fn is <= max_chars.
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if size_fn(text[i : i + mid]) <= max_chars:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        out.append(text[i : i + best])
        i += best
    return out


def _overlap_prefix(prev: str, overlap_chars: int, size_fn: Callable[[str], int]) -> str:
    """Return a trailing window of ``prev`` (size <= ``overlap_chars``) for the next chunk.

    Takes the LARGEST suffix of ``prev`` whose ``size_fn`` does not exceed
    ``overlap_chars`` (an upper bound, so the caller's max budget is never blown),
    then snaps to a word boundary so the overlap does not start mid-word. Returns
    "" when overlap is disabled or ``prev`` is empty.
    """
    if overlap_chars <= 0 or not prev:
        return ""
    n = len(prev)
    # Largest suffix length whose size_fn is <= overlap_chars (upper-bounded).
    cut = n
    for length in range(1, n + 1):
        if size_fn(prev[n - length :]) > overlap_chars:
            cut = n - length + 1
            break
    else:
        cut = 0
    window = prev[cut:]
    # Snap to a word boundary: drop a leading partial word if a space exists. This
    # only shrinks the window, so the size bound still holds.
    space = window.find(" ")
    if space != -1 and space + 1 < len(window):
        window = window[space + 1 :]
    return window


def recursive_split(
    text: str,
    *,
    target_chars: int,
    max_chars: int,
    overlap_chars: int,
    size_fn: Callable[[str], int],
) -> list[str]:
    """Split ``text`` into overlapping pieces, each no larger than ``max_chars``.

    Two phases. Phase 1 greedily packs natural-boundary atoms (paragraph → line →
    sentence → soft → word → hard cut) into clean *bodies* of up to
    ``target_chars - overlap_chars`` (minus one more char when overlap is active,
    to reserve the join space) — never interleaving overlap or hard cuts, so a body
    always ends on a real atom boundary (no mid-word cuts). Phase 2 prepends each
    body (after the first) with a word-boundary overlap window of at most
    ``overlap_chars`` taken from the previous body, joined with a single space. The
    reserved headroom guarantees ``len(body) + len(overlap) <= max_chars`` for ALL
    configs, including ``target_chars == max_chars`` where the join space would
    otherwise push the emitted length to ``max_chars + 1``. Any single atom larger
    than the body budget is hard-cut up front (the termination guarantee). Returned
    pieces are stripped and never empty.

    :returns: ordered chunk texts. For ``text`` already within ``max_chars`` a
        single-element list ``[text.strip()]`` is returned (no overlap added).
    """
    stripped = text.strip()
    if not stripped:
        return []
    if size_fn(stripped) <= max_chars:
        return [stripped]

    # Reserve overlap headroom so a body PLUS a later overlap prefix still fits
    # within max. The overlap window (size <= overlap_chars) is joined to the body
    # with a single space, so the emitted length is
    # ``len(overlap) + 1 + len(body)``. Reserving that join space (the ``- 1``,
    # only when overlap is active) keeps ``len(body) + len(overlap) <= max_chars``
    # even when ``target_chars == max_chars`` — otherwise the seam pushes the
    # emitted length to ``max_chars + 1`` for that config. All sizing below targets
    # this budget.
    join_seam = 1 if overlap_chars > 0 else 0
    body_budget = max(1, target_chars - overlap_chars - join_seam)

    atoms = _atomic_pieces(stripped)
    # Hard-cut any atom larger than the body budget up front, so packing never
    # carries an over-budget unit and a body + overlap can never exceed target.
    expanded: list[str] = []
    for atom in atoms:
        a = atom.strip()
        if not a:
            continue
        if size_fn(a) > body_budget:
            expanded.extend(_hard_cut(a, body_budget, size_fn))
        else:
            expanded.append(a)

    # Phase 1: pack atoms into clean (no-overlap) bodies up to body_budget. We do
    # NOT interleave overlap or hard-cuts here, so bodies always end on a real
    # atom boundary (no mid-word cuts).
    bodies: list[str] = []
    buffer = ""
    for atom in expanded:
        candidate = f"{buffer} {atom}".strip() if buffer else atom
        if buffer and size_fn(candidate) > body_budget:
            bodies.append(buffer)
            buffer = atom
        else:
            buffer = candidate
    if buffer:
        bodies.append(buffer)

    # Phase 2: prepend each body (except the first) with a clean, word-boundary
    # overlap window taken from the previous body, joined with a single space.
    # Because each body is <= body_budget = target - overlap - join_seam, the
    # emitted ``overlap + " " + body`` stays within max for every config (incl.
    # target == max).
    chunks: list[str] = []
    for i, body in enumerate(bodies):
        if i == 0 or overlap_chars <= 0:
            chunks.append(body)
            continue
        prefix = _overlap_prefix(bodies[i - 1], overlap_chars, size_fn)
        chunks.append(f"{prefix} {body}".strip() if prefix else body)
    return [c for c in (chunk.strip() for chunk in chunks) if c]


__all__ = ["recursive_split"]
