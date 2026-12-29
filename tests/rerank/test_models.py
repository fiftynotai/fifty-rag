"""Rerank settings: defaults, validation, key redaction."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from fifty_rag.rerank.models import (
    RerankerConfig,
)
from tests.rerank.conftest import FAKE_API_KEY

# --- RerankerConfig: defaults ------------------------------------------------


def test_config_defaults() -> None:
    cfg = RerankerConfig(api_key=SecretStr(FAKE_API_KEY))
    assert cfg.backend == "openai"
    # Both must be set before a reranker can be built.
    assert cfg.model == ""
    assert cfg.base_url is None
    assert cfg.timeout == 60.0
    assert cfg.prompt_override is None


def test_config_requires_api_key() -> None:
    with pytest.raises(ValidationError):
        RerankerConfig()  # type: ignore[call-arg]


def test_config_rejects_unknown_backend() -> None:
    with pytest.raises(ValidationError):
        RerankerConfig(api_key=SecretStr(FAKE_API_KEY), backend="cohere")  # type: ignore[arg-type]


# --- RerankerConfig: extra="forbid" ------------------------------------------


def test_config_rejects_unknown_field() -> None:
    """``extra="forbid"`` rejects any field not declared on the model."""
    with pytest.raises(ValidationError):
        RerankerConfig(api_key=SecretStr(FAKE_API_KEY), unknown_field="x")  # type: ignore[call-arg]


# --- RerankerConfig: SecretStr redaction (no-leak) ---------------------------


def test_config_secret_key_redacted_in_repr_and_str() -> None:
    cfg = RerankerConfig(api_key=SecretStr(FAKE_API_KEY))
    assert FAKE_API_KEY not in repr(cfg)
    assert FAKE_API_KEY not in str(cfg)
    # The raw value is only recoverable through the explicit accessor.
    assert cfg.api_key.get_secret_value() == FAKE_API_KEY


def test_config_secret_key_redacted_in_model_dump() -> None:
    """Neither ``model_dump()`` nor ``model_dump_json()`` exposes the raw secret."""
    cfg = RerankerConfig(api_key=SecretStr(FAKE_API_KEY), model="m", base_url="http://x")
    dumped = cfg.model_dump()
    assert FAKE_API_KEY not in repr(dumped)
    assert FAKE_API_KEY not in cfg.model_dump_json()
