"""Citations round-trip through stored metadata; results are frozen."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fifty_rag.chunk.models import Chunk
from fifty_rag.retrieve.models import Citation, RetrievalResult, RetrievedChunk
from fifty_rag.store import build_record

# --- Citation.from_metadata round-trip (inverse of the store scalarization) ---


def test_from_metadata_round_trips_build_record() -> None:
    """A record built by the store re-hydrates to the original tuple shapes."""
    chunk = Chunk(
        text="body",
        doc_id="finance-guide",
        lang="en",
        heading_path=("Article 1", "Scope"),
        pages=(2, 3),
        index=5,
    )
    record = build_record(chunk, (0.1, 0.2, 0.3))
    citation = Citation.from_metadata(record.metadata)
    assert citation.doc_id == "finance-guide"
    assert citation.lang == "en"
    assert citation.heading_path == ("Article 1", "Scope")
    assert citation.pages == (2, 3)
    assert citation.index == 5


def test_from_metadata_empty_heading_path_is_empty_tuple() -> None:
    chunk = Chunk(text="body", doc_id="s", lang="ar", heading_path=(), pages=(0,), index=0)
    citation = Citation.from_metadata(build_record(chunk, (1.0,)).metadata)
    assert citation.heading_path == ()


def test_from_metadata_single_page() -> None:
    meta: dict[str, str | int | float | bool] = {
        "doc_id": "s",
        "lang": "en",
        "heading_path": "",
        "pages": "2",
        "index": 0,
    }
    assert Citation.from_metadata(meta).pages == (2,)


def test_from_metadata_multi_page() -> None:
    meta: dict[str, str | int | float | bool] = {
        "doc_id": "s",
        "lang": "en",
        "heading_path": "",
        "pages": "0,1,2",
        "index": 0,
    }
    assert Citation.from_metadata(meta).pages == (0, 1, 2)


def test_from_metadata_absent_pages_is_empty_tuple() -> None:
    meta: dict[str, str | int | float | bool] = {"doc_id": "s", "lang": "en", "index": 0}
    assert Citation.from_metadata(meta).pages == ()


def test_from_metadata_single_heading_segment() -> None:
    meta: dict[str, str | int | float | bool] = {
        "doc_id": "s",
        "lang": "ar",
        "heading_path": '["المادة 1"]',
        "pages": "0",
        "index": 1,
    }
    assert Citation.from_metadata(meta).heading_path == ("المادة 1",)


# --- frozen + validation ------------------------------------------------------


def _citation() -> Citation:
    return Citation(doc_id="s", lang="en", heading_path=(), pages=(0,), index=0)


def test_citation_is_frozen() -> None:
    citation = _citation()
    with pytest.raises(ValidationError):
        citation.doc_id = "other"  # type: ignore[misc]


def test_retrieved_chunk_rejects_score_above_one() -> None:
    with pytest.raises(ValidationError):
        RetrievedChunk(text="body", score=1.5, citation=_citation())


def test_retrieved_chunk_rejects_negative_score() -> None:
    with pytest.raises(ValidationError):
        RetrievedChunk(text="body", score=-0.01, citation=_citation())


def test_retrieved_chunk_rejects_empty_text() -> None:
    with pytest.raises(ValidationError):
        RetrievedChunk(text="", score=0.5, citation=_citation())


def test_retrieved_chunk_is_frozen() -> None:
    chunk = RetrievedChunk(text="body", score=0.5, citation=_citation())
    with pytest.raises(ValidationError):
        chunk.score = 0.9  # type: ignore[misc]


def test_retrieval_result_is_frozen_and_defaults_to_empty_chunks() -> None:
    result = RetrievalResult(query="q", lang="en")
    assert result.chunks == ()
    with pytest.raises(ValidationError):
        result.query = "other"  # type: ignore[misc]


def test_any_language_and_no_language_round_trip() -> None:
    for lang in ("fr", None):
        chunk = Chunk(text="body", doc_id="s", lang=lang, pages=(0,), index=0)
        assert Citation.from_metadata(build_record(chunk, (1.0,)).metadata).lang == lang


def test_page_numbers_start_at_one() -> None:
    assert Citation(doc_id="s", pages=(0, 4), index=0).page_numbers == (1, 5)
