"""``EmbeddingResult``: invariants and frozenness."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fifty_rag.embed.models import EmbeddingResult

# --- EmbeddingResult ---------------------------------------------------------


def test_embedding_result_accepts_consistent_vectors() -> None:
    res = EmbeddingResult(vectors=((0.1, 0.2), (0.3, 0.4)), dim=2)
    assert res.dim == 2
    assert len(res.vectors) == 2


def test_embedding_result_allows_empty_vectors() -> None:
    res = EmbeddingResult(vectors=(), dim=4)
    assert res.vectors == ()


def test_embedding_result_empty_batch_dim_is_not_meaningful() -> None:
    """Documented contract: for an empty batch, ``dim`` is a placeholder.

    The type stays ``int`` (never ``None``) for uniformity, and the model accepts
    any positive ``dim`` alongside empty ``vectors`` precisely because it carries no
    meaning there — the backends return ``dim=1`` and callers must not rely on it.
    """
    placeholder = EmbeddingResult(vectors=(), dim=1)  # what the backends return
    assert placeholder.vectors == ()
    # The same empty result is equally valid with any other positive dim, proving
    # dim is not a load-bearing value when there are no vectors to measure.
    assert EmbeddingResult(vectors=(), dim=768).vectors == ()


def test_embedding_result_rejects_dim_mismatch() -> None:
    with pytest.raises(ValidationError):
        EmbeddingResult(vectors=((0.1, 0.2, 0.3),), dim=2)


def test_embedding_result_rejects_ragged_vectors() -> None:
    with pytest.raises(ValidationError):
        EmbeddingResult(vectors=((0.1, 0.2), (0.3,)), dim=2)


def test_embedding_result_rejects_nonpositive_dim() -> None:
    with pytest.raises(ValidationError):
        EmbeddingResult(vectors=(), dim=0)


def test_embedding_result_is_frozen() -> None:
    res = EmbeddingResult(vectors=((1.0,),), dim=1)
    with pytest.raises(ValidationError):
        res.dim = 2  # type: ignore[misc]
