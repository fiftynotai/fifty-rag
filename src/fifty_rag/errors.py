"""Exceptions raised by fifty-rag. Catch :class:`RagError` to catch them all.

Every error carries ``context``, a dict of non-secret details for logs. API keys and
query text are never put in it.
"""

from __future__ import annotations

from typing import Any


class RagError(Exception):
    """Base class for every exception raised by fifty-rag.

    Attributes:
        message: The human-readable message, also in ``args[0]``.
        context: Structured, non-secret details. Always a dict, never ``None``.
    """

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context if context is not None else {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.message!r}, context={self.context!r})"


class IngestionError(RagError):
    """A document could not be loaded."""


class ExtractionError(IngestionError):
    """A file is missing, corrupt, wrongly encoded or of an unsupported type."""


class EmptyDocumentError(IngestionError):
    """A document was read but holds no text, such as a scanned PDF without OCR."""


class ManifestError(RagError):
    """A corpus manifest is unreadable, malformed or points outside its folder."""


class EmbeddingError(RagError):
    """Umbrella for embedding and vector-store failures."""


class EmbeddingBackendError(EmbeddingError):
    """An embedding request failed or returned a malformed response."""


class VectorStoreError(EmbeddingError):
    """A vector-store operation failed."""


class ChatError(RagError):
    """A chat model failed to write an answer."""


class EvaluationError(RagError):
    """A file of evaluation cases is unreadable or malformed."""


class RerankError(RagError):
    """A rerank request failed or its answer could not be parsed.

    The retriever catches this and returns the original ranking, so a rerank outage
    does not fail a search.
    """


__all__ = [
    "ChatError",
    "EmbeddingBackendError",
    "EmbeddingError",
    "EmptyDocumentError",
    "EvaluationError",
    "ExtractionError",
    "IngestionError",
    "ManifestError",
    "RagError",
    "RerankError",
    "VectorStoreError",
]
