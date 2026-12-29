"""Tests for the Chunk + ChunkConfig models — frozen, validated, seam present."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fifty_rag.chunk.models import Chunk, ChunkConfig


def test_chunk_is_frozen_and_forbids_extra() -> None:
    c = Chunk(text="body", doc_id="s", lang="en", pages=(0,), index=0)
    with pytest.raises(ValidationError):
        Chunk(text="body", doc_id="s", lang="en", pages=(0,), index=0, bogus=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        c.text = "mutated"  # type: ignore[misc]


def test_chunk_rejects_empty_text() -> None:
    with pytest.raises(ValidationError):
        Chunk(text="", doc_id="s", lang="en", pages=(0,), index=0)


def test_chunk_rejects_empty_pages() -> None:
    with pytest.raises(ValidationError):
        Chunk(text="body", doc_id="s", lang="en", pages=(), index=0)


def test_chunk_rejects_negative_index() -> None:
    with pytest.raises(ValidationError):
        Chunk(text="body", doc_id="s", lang="en", pages=(0,), index=-1)


def test_chunk_heading_path_defaults_to_empty_tuple() -> None:
    c = Chunk(text="body", doc_id="s", lang="en", pages=(0,), index=0)
    assert c.heading_path == ()


def test_config_defaults() -> None:
    cfg = ChunkConfig()
    assert cfg.target_chars == 1000
    assert cfg.max_chars == 1400
    assert cfg.overlap_chars == 150
    assert cfg.size_fn("abc") == 3  # default is len


def test_config_rejects_max_below_target() -> None:
    with pytest.raises(ValidationError):
        ChunkConfig(target_chars=1000, max_chars=500)


def test_config_rejects_overlap_ge_target() -> None:
    with pytest.raises(ValidationError):
        ChunkConfig(target_chars=100, overlap_chars=100)


def test_config_accepts_injected_size_fn() -> None:
    cfg = ChunkConfig(size_fn=lambda s: len(s.split()))
    assert cfg.size_fn("one two three") == 3
