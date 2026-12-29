"""A small synthetic Arabic and English corpus with a manifest."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.ingest.synthetic import make_arabic_pdf, make_docx, make_text_pdf

# Synthetic bodies. The Arabic string is deliberately short single-word tokens so
# codepoint round-trip assertions are clean regardless of show order.
EN_DOCX_BODY = "Contracts and procurement guide body content for the English DOCX fixture."
AR_PDF_BODY = "وثيقة عربية رقمية"


def row(file: str, doc_id: str, lang: str | None = None, **fields: object) -> dict[str, object]:
    """One manifest row."""
    return {"file": file, "doc_id": doc_id, "lang": lang, **fields}


def write_manifest(corpus: Path, rows: list[dict[str, object]]) -> Path:
    """Write a manifest into ``corpus`` and return its path."""
    path = corpus / "manifest.json"
    path.write_text(json.dumps({"generated_by": "tests", "files": rows}), encoding="utf-8")
    return path


@pytest.fixture
def corpus_root(tmp_path: Path) -> Path:
    """An empty corpus skeleton (``ar/`` + ``en/``) under tmp_path."""
    corpus = tmp_path / "corpus"
    (corpus / "ar").mkdir(parents=True)
    (corpus / "en").mkdir(parents=True)
    return corpus


@pytest.fixture
def corpus(corpus_root: Path) -> Callable[[], tuple[Path, Path]]:
    """Factory: build a synthetic ar(PDF)+en(DOCX) corpus + manifest.

    Returns ``(root, manifest_path)``. One Arabic PDF, one English DOCX, plus a
    multi-page English PDF so per-page extraction has something to chew on.
    """

    def _make() -> tuple[Path, Path]:
        make_arabic_pdf(corpus_root / "ar" / "leave-guide.ar.pdf", [AR_PDF_BODY])
        make_docx(corpus_root / "en" / "contracts-guide.en.docx", EN_DOCX_BODY)
        make_text_pdf(
            corpus_root / "en" / "finance-guide.en.pdf",
            ["Finance guide page one body text.", "Finance guide page two body text."],
        )
        rows = [
            row(
                "ar/leave-guide.ar.pdf",
                "leave-guide",
                "ar",
                source="email",
                title="Leave Guide",
                version="2",
            ),
            row(
                "en/contracts-guide.en.docx",
                "contracts-guide",
                "en",
                title="Contracts Guide",
            ),
            row("en/finance-guide.en.pdf", "finance-guide", "en"),
        ]
        manifest_path = write_manifest(corpus_root, rows)
        return corpus_root, manifest_path

    return _make
