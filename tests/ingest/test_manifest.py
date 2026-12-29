"""The manifest loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fifty_rag.errors import ManifestError
from fifty_rag.ingest.manifest import load_corpus_manifest
from tests.ingest.conftest import row, write_manifest


def test_loads_manifest(tmp_path: Path) -> None:
    rows = [
        row("leave-guide.ar.pdf", "leave-guide", "ar", title="Leave", version="2"),
        row("finance-guide.en.pdf", "finance-guide", "en"),
    ]
    manifest_path = write_manifest(tmp_path, rows)
    manifest = load_corpus_manifest(manifest_path)
    assert len(manifest.rows) == 2
    ar = manifest.rows[0]
    assert ar.doc_id == "leave-guide"
    assert ar.lang == "ar"
    assert ar.title == "Leave"
    assert ar.version == "2"


def test_row_projects_to_metadata(tmp_path: Path) -> None:
    rows = [row("x-guide.en.pdf", "x-guide", "en", source="email", title="X")]
    manifest = load_corpus_manifest(write_manifest(tmp_path, rows))
    meta = manifest.rows[0].to_metadata()
    assert meta.file == "x-guide.en.pdf"
    assert meta.doc_id == "x-guide"
    assert meta.lang == "en"
    assert meta.source == "email"
    assert meta.title == "X"


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ManifestError):
        load_corpus_manifest(tmp_path / "does-not-exist.json")


def test_invalid_json_raises(tmp_path: Path) -> None:
    p = tmp_path / "manifest.json"
    p.write_text("{ not valid json", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_corpus_manifest(p)


def test_top_level_not_object_raises(tmp_path: Path) -> None:
    p = tmp_path / "manifest.json"
    p.write_text("[]", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_corpus_manifest(p)


def test_missing_files_array_raises(tmp_path: Path) -> None:
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"version": "1.1.0"}), encoding="utf-8")
    with pytest.raises(ManifestError):
        load_corpus_manifest(p)


def test_row_missing_required_key_raises(tmp_path: Path) -> None:
    """A row missing an ingestion-required key -> ManifestError naming the key."""
    entry = row("leave-guide.ar.pdf", "leave-guide", "ar")
    del entry["doc_id"]  # required for ingestion
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"files": [entry]}), encoding="utf-8")
    with pytest.raises(ManifestError) as exc:
        load_corpus_manifest(p)
    assert "doc_id" in str(exc.value)


def test_only_file_and_doc_id_are_required(tmp_path: Path) -> None:
    p = tmp_path / "manifest.json"
    p.write_text('{"files": [{"file": "a.pdf", "doc_id": "a", "unknown": 1}]}')
    meta = load_corpus_manifest(p).rows[0].to_metadata()
    assert (meta.file, meta.doc_id, meta.lang, meta.extra) == ("a.pdf", "a", None, {})


def test_custom_metadata_and_any_language(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, [row("a.pdf", "a", "fr", metadata={"team": "x", "n": 2})])
    meta = load_corpus_manifest(manifest).rows[0].to_metadata()
    assert (meta.lang, meta.extra) == ("fr", {"team": "x", "n": 2})


@pytest.mark.parametrize(
    "bad", [{"metadata": {"lang": "x"}}, {"metadata": {"a": []}}, {"title": 3}]
)
def test_invalid_row_raises(tmp_path: Path, bad: dict[str, object]) -> None:
    manifest = write_manifest(tmp_path, [{**row("a.pdf", "a"), **bad}])
    with pytest.raises(ManifestError, match="row 0"):
        load_corpus_manifest(manifest)


def test_same_document_listed_twice_raises(tmp_path: Path) -> None:
    ok = write_manifest(tmp_path, [row("a.pdf", "a", "en"), row("b.pdf", "a", "ar")])
    assert len(load_corpus_manifest(ok).rows) == 2
    bad = write_manifest(tmp_path, [row("a.pdf", "a", "en"), row("b.pdf", "a", "en")])
    with pytest.raises(ManifestError, match="same doc_id"):
        load_corpus_manifest(bad)
