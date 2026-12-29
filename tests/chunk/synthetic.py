"""Builds ``IngestedDocument`` objects straight from strings."""

from __future__ import annotations

from fifty_rag.ingest.models import DocumentMetadata, Ext, IngestedDocument, PageText
from fifty_rag.ingest.normalize import normalize_text


def make_document(
    pages: list[str],
    *,
    doc_id: str = "test-guide",
    lang: str | None = "en",
    ext: Ext = "pdf",
    normalize: bool = True,
) -> IngestedDocument:
    """Build an :class:`IngestedDocument` from per-page raw strings.

    :param pages: one string per page; each is run through ``normalize_text``
        (unless ``normalize=False``) to mirror the runtime shape.
    :param doc_id/lang/ext: metadata knobs (defaults make a generic EN PDF).
    :param normalize: set ``False`` to store the page text verbatim (for tests
        that want to control exact whitespace).
    """
    page_texts = [normalize_text(p) if normalize else p for p in pages]
    page_models = tuple(PageText(index=i, text=t) for i, t in enumerate(page_texts))
    full_text = "\n".join(t for t in page_texts if t).strip()
    meta = DocumentMetadata(
        file=f"{doc_id}.{lang}.{ext}",
        doc_id=doc_id,
        lang=lang,
        source="endpoint",
    )
    return IngestedDocument(metadata=meta, ext=ext, text=full_text, pages=page_models)
