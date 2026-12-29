"""Embedding models: invariants, frozenness, key redaction."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from fifty_rag.embed.models import (
    QWEN3_QUERY_INSTRUCTION,
    EmbedderConfig,
    EmbeddingResult,
)
from tests.embed.conftest import FAKE_API_KEY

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


# --- EmbedderConfig ----------------------------------------------------------


def test_config_defaults() -> None:
    cfg = EmbedderConfig(api_key=SecretStr(FAKE_API_KEY))
    assert cfg.backend == "gemini"
    assert cfg.model == "gemini-embedding-2"
    assert cfg.base_url is None
    assert cfg.timeout == 60.0


def test_config_query_instruction_default() -> None:
    """No prefix by default: only some models want one."""
    cfg = EmbedderConfig(api_key=SecretStr(FAKE_API_KEY))
    assert cfg.query_instruction is None
    assert QWEN3_QUERY_INSTRUCTION.startswith("Instruct:")


def test_config_requires_api_key() -> None:
    with pytest.raises(ValidationError):
        EmbedderConfig()  # type: ignore[call-arg]


def test_config_rejects_unknown_backend() -> None:
    with pytest.raises(ValidationError):
        EmbedderConfig(api_key=SecretStr(FAKE_API_KEY), backend="anthropic")  # type: ignore[arg-type]


def test_config_secret_key_redacted_in_repr_and_str() -> None:
    cfg = EmbedderConfig(api_key=SecretStr(FAKE_API_KEY))
    assert FAKE_API_KEY not in repr(cfg)
    assert FAKE_API_KEY not in str(cfg)
    # The raw value is only recoverable through the explicit accessor.
    assert cfg.api_key.get_secret_value() == FAKE_API_KEY
