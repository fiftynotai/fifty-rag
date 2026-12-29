"""Record ids and metadata."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fifty_rag.chunk.models import Chunk
from fifty_rag.store import EmbeddingRecord, build_record, deterministic_id


def test_id_is_stable_and_ignores_text() -> None:
    a = Chunk(text="original", doc_id="d", lang="en", pages=(0,), index=0)
    b = Chunk(text="edited", doc_id="d", lang="en", pages=(0,), index=0)
    assert build_record(a, (1.0,)).id == build_record(b, (1.0,)).id
    assert len(build_record(a, (1.0,)).id) == 64


def test_id_varies_with_every_part_of_the_position() -> None:
    ids = {
        deterministic_id(doc_id="d", lang="en", pages=(0,), index=0),
        deterministic_id(doc_id="d", lang="en", pages=(0,), index=1),
        deterministic_id(doc_id="d", lang="ar", pages=(0,), index=0),
        deterministic_id(doc_id="d", lang=None, pages=(0,), index=0),
        deterministic_id(doc_id="e", lang="en", pages=(0,), index=0),
        deterministic_id(doc_id="d", lang="en", pages=(1,), index=0),
    }
    assert len(ids) == 6


def test_id_parts_cannot_run_into_each_other() -> None:
    assert deterministic_id(doc_id="a|en", lang="x", pages=(0,), index=0) != deterministic_id(
        doc_id="a", lang="en|x", pages=(0,), index=0
    )


def test_metadata_is_flat() -> None:
    chunk = Chunk(
        text="body",
        doc_id="d",
        lang="en",
        title="Guide",
        heading_path=("A > B", "C"),
        pages=(2, 3),
        index=5,
        metadata={"team": "support", "year": 2026},
    )
    assert build_record(chunk, (0.1,)).metadata == {
        "doc_id": "d",
        "lang": "en",
        "title": "Guide",
        "heading_path": '["A > B", "C"]',
        "pages": "2,3",
        "page_first": 2,
        "page_last": 3,
        "index": 5,
        "team": "support",
        "year": 2026,
    }


def test_record_rejects_empty_id_and_document_and_is_frozen() -> None:
    with pytest.raises(ValidationError):
        EmbeddingRecord(id="", embedding=(0.1,), document="t", metadata={})
    with pytest.raises(ValidationError):
        EmbeddingRecord(id="x", embedding=(0.1,), document="", metadata={})
    record = EmbeddingRecord(id="x", embedding=(0.1,), document="t", metadata={})
    with pytest.raises(ValidationError):
        record.id = "y"  # type: ignore[misc]
