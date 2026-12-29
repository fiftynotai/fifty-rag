"""``FakeEmbedder``: deterministic vectors with no network, for tests and offline demos.

Texts that share words get similar vectors, so a demo returns sensible results. It knows
nothing about meaning: use a real embedding model for anything else.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

from fifty_rag.embed.models import EmbeddingResult

_WORD_RE = re.compile(r"\w+")


class FakeEmbedder:
    """Deterministic in-process embedder for tests and offline indexing.

    Args:
        dim: Vector dimensionality every embedding will have (default 256).
    """

    def __init__(self, *, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = dim
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Return deterministic unit vectors, one per text, in input order."""
        self.document_calls.append(list(texts))
        vectors = tuple(self._vector(t) for t in texts)
        return EmbeddingResult(vectors=vectors, dim=self.dim)

    def embed_query(self, text: str) -> EmbeddingResult:
        """Return the deterministic unit vector for a single query text."""
        self.query_calls.append(text)
        return EmbeddingResult(vectors=(self._vector(text),), dim=self.dim)

    def _vector(self, text: str) -> tuple[float, ...]:
        """Sum one pseudo-random vector per distinct word, then scale to unit length."""
        words = sorted(set(_WORD_RE.findall(text.casefold()))) or [text]
        total = [0.0] * self.dim
        for word in words:
            for i, value in enumerate(self._word_vector(word)):
                total[i] += value
        norm = math.hypot(*total)
        if norm == 0.0:
            return (1.0,) + (0.0,) * (self.dim - 1)
        return tuple(x / norm for x in total)

    def _word_vector(self, word: str) -> list[float]:
        raw: list[float] = []
        while len(raw) < self.dim:
            digest = hashlib.sha256(f"{len(raw)}:{word}".encode()).digest()
            raw.extend((b / 127.5) - 1.0 for b in digest)
        return raw[: self.dim]


__all__ = ["FakeEmbedder"]
