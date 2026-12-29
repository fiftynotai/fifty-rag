"""Words and BM25 scores for keyword search, shared by every store.

Words are compared without case, accents or Arabic vowel marks, so ``Café`` finds ``cafe``.
Scripts written without spaces (Chinese, Japanese, Thai and similar) are split into pairs of
characters. There is no stemming: ``refund`` does not find ``refunds``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Final

BM25_K1: Final[float] = 1.2
BM25_B: Final[float] = 0.75

# Latin accents, Arabic vowel marks and the Arabic letter stretcher.
_IGNORED_RE = re.compile("[\u0300-\u036f\u064b-\u065f\u0670\u0640]")
_FOLD = str.maketrans({"ى": "ي", "ة": "ه"})
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    "\U00020000-\U0003ffff"
)
_UNSPACED_RUN_RE = re.compile(f"([{_UNSPACED}]+)")


def tokenize(text: str) -> list[str]:
    """Split ``text`` into normalized words, in order and with repeats."""
    text = unicodedata.normalize("NFKD", text).casefold()
    text = unicodedata.normalize("NFC", _IGNORED_RE.sub("", text)).translate(_FOLD)
    # Vowel signs of Indic scripts are marks, which ``\\w`` leaves out.
    words = "".join(
        c if c.isalnum() or unicodedata.category(c)[0] == "M" else " " for c in text
    ).split()
    tokens: list[str] = []
    for word in words:
        for part in _UNSPACED_RUN_RE.split(word):
            if len(part) > 1 and _UNSPACED_RUN_RE.match(part):
                tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
            elif part:
                tokens.append(part)
    return tokens


def idf(total: int, containing: int) -> float:
    """Return how much a word counts, given how many of ``total`` chunks contain it."""
    return math.log(1 + (total - containing + 0.5) / (containing + 0.5))


def term_weight(count: int, length: int, average: float) -> float:
    """Return the BM25 weight of a word found ``count`` times in ``length`` words."""
    norm = 1 - BM25_B + BM25_B * length / (average or 1.0)
    return count * (BM25_K1 + 1) / (count + BM25_K1 * norm)


def bm25(query: str, documents: Sequence[Sequence[str]], *, total: int) -> list[float]:
    """Score tokenized ``documents`` for ``query``; 0 means no word in common.

    ``documents`` may leave out chunks that share no word with the query, as long as
    ``total`` counts them.
    """
    terms = set(tokenize(query))
    counts = [Counter(t for t in doc if t in terms) for doc in documents]
    containing = Counter(term for count in counts for term in count)
    weights = {term: idf(total, n) for term, n in containing.items()}
    average = sum(map(len, documents)) / len(documents) if documents else 0.0
    return [
        sum(weights[t] * term_weight(n, len(doc), average) for t, n in count.items())
        for count, doc in zip(counts, documents, strict=True)
    ]


__all__ = ["bm25", "idf", "term_weight", "tokenize"]
