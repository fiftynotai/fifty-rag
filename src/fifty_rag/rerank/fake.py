"""``FakeReranker``: deterministic, offline reranking by shared words, for tests and demos."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Word tokens for the lexical-overlap heuristic. ``\w+`` with ``re.UNICODE`` (the
# Python 3 default) matches Arabic script too, so the fake reorders ar and en
# passages alike — enough to exercise the bilingual rerank wiring offline.
_WORD_RE = re.compile(r"\w+")


def _tokens(text: str) -> set[str]:
    """Case-folded word-token set for the overlap heuristic (ar + en)."""
    return {m.group(0).casefold() for m in _WORD_RE.finditer(text)}


class FakeReranker:
    """Deterministic in-process reranker for tests and offline wiring.

    Ranks candidate passages by how many query word-tokens they contain
    (descending), breaking ties by original index (ascending) so the reorder is
    fully deterministic and stable.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, query: str, passages: Sequence[str], *, top_n: int) -> tuple[int, ...]:
        """Return best-first passage indices by query-token overlap, trimmed to ``top_n``.

        Empty ``passages`` yields ``()`` with no work (empty in → empty out).
        """
        self.calls.append((query, list(passages), top_n))
        if not passages:
            return ()
        query_tokens = _tokens(query)
        # Score every candidate by overlap; sort by (-overlap, original index) so
        # higher overlap ranks first and ties keep retrieval order.
        ranked = sorted(
            range(len(passages)),
            key=lambda i: (-len(query_tokens & _tokens(passages[i])), i),
        )
        return tuple(ranked[:top_n])


__all__ = ["FakeReranker"]
