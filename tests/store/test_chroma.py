"""What is specific to ``ChromaStore``: persistence, collections, errors, inspection."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import chromadb
import pytest

from fifty_rag.errors import VectorStoreError
from fifty_rag.store import ChromaStore, EmbeddingRecord, inspect_chroma_store


def _record(record_id: str = "a") -> EmbeddingRecord:
    return EmbeddingRecord(id=record_id, embedding=(1.0, 0.0), document="t", metadata={"k": 1})


def test_data_survives_reopening(tmp_path: Path) -> None:
    ChromaStore(tmp_path / "db").upsert([_record()])
    assert ChromaStore(str(tmp_path / "db")).ids() == ["a"]


def test_collections_in_one_folder_are_separate(tmp_path: Path) -> None:
    one = ChromaStore(tmp_path, collection="one")
    two = ChromaStore(tmp_path, collection="two")
    one.upsert([_record()])
    assert (one.count(), two.count()) == (1, 0)


def test_from_client(tmp_path: Path) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path))
    store = ChromaStore.from_client(client, collection="mine")
    store.upsert([_record()])
    assert client.get_collection("mine").count() == 1
    assert "mine" in repr(store)


def test_batches_larger_than_chroma_allows(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path)
    store._batch_size = lambda: 2  # type: ignore[method-assign]
    store.upsert([_record(str(i)) for i in range(5)])
    assert store.count() == 5
    store.delete([str(i) for i in range(4)])
    assert store.ids() == ["4"]


def test_refuses_a_collection_with_another_metric(tmp_path: Path) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path))
    client.create_collection("old", embedding_function=None)
    with pytest.raises(VectorStoreError, match="'l2'"):
        ChromaStore.from_client(client, collection="old").count()


def test_backend_failure_is_wrapped() -> None:
    class Broken:
        def get_or_create_collection(self, **_: Any) -> Any:
            raise RuntimeError("boom")

    with pytest.raises(VectorStoreError) as exc:
        ChromaStore.from_client(Broken(), collection="mine").count()
    assert exc.value.context == {
        "collection": "mine",
        "action": "count",
        "wrapped": "RuntimeError",
    }


def test_unopenable_path_is_wrapped(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(VectorStoreError) as exc:
        ChromaStore(blocker / "db")
    assert exc.value.context["path"] == str(blocker / "db")


def test_missing_chromadb_says_how_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__

    def no_chroma(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "chromadb":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_chroma)
    with pytest.raises(VectorStoreError, match=r"fifty-rag\[chroma\]"):
        ChromaStore(tmp_path)


# --- inspect_chroma_store ----------------------------------------------------


def test_inspect_ok(tmp_path: Path) -> None:
    ChromaStore(tmp_path, collection="mine").upsert([_record()])
    found = inspect_chroma_store(tmp_path, collection="mine")
    assert (found.state, found.chunks) == ("ok", 1)


@pytest.mark.parametrize("path", ["", "  "])
def test_inspect_blank_path_is_missing(path: str) -> None:
    assert inspect_chroma_store(path).state == "missing"


def test_inspect_missing_folder_does_not_create_it(tmp_path: Path) -> None:
    assert inspect_chroma_store(tmp_path / "nope").state == "missing"
    assert not (tmp_path / "nope").exists()


def test_inspect_does_not_create_the_collection(tmp_path: Path) -> None:
    ChromaStore(tmp_path, collection="other").upsert([_record()])
    assert inspect_chroma_store(tmp_path, collection="mine").state == "empty"
    names = {c.name for c in chromadb.PersistentClient(path=str(tmp_path)).list_collections()}
    assert names == {"other"}


def test_inspect_empty_collection(tmp_path: Path) -> None:
    ChromaStore(tmp_path).count()
    assert inspect_chroma_store(tmp_path).state == "empty"


def test_inspect_corrupt_store_is_unopenable(tmp_path: Path) -> None:
    (tmp_path / "chroma.sqlite3").write_bytes(b"not a database" * 100)
    found = inspect_chroma_store(tmp_path)
    assert found.state == "unopenable"
    assert found.wrapped
