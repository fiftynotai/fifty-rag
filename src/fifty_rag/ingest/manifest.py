"""Optional corpus manifest: a JSON file listing documents and their metadata.

.. code-block:: json

    {"files": [{"file": "en/handbook.pdf", "doc_id": "handbook", "lang": "en",
                "metadata": {"team": "support"}}]}

``file`` and ``doc_id`` are required. ``lang``, ``source``, ``title``, ``version`` and
``metadata`` are optional, and any other key is ignored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from fifty_rag.errors import ManifestError
from fifty_rag.ingest.models import DocumentMetadata, Scalar, check_custom_metadata

_REQUIRED_ROW_KEYS = ("file", "doc_id")


class ManifestRow(BaseModel):
    """One document listed in a manifest."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    file: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    lang: str | None = Field(default=None, min_length=1)
    source: str | None = None
    title: str | None = None
    version: str | None = None
    metadata: dict[str, Scalar] = Field(default_factory=dict)

    _check_metadata = field_validator("metadata")(check_custom_metadata)

    def to_metadata(self) -> DocumentMetadata:
        """Convert the row to :class:`DocumentMetadata`."""
        return DocumentMetadata(
            doc_id=self.doc_id,
            file=self.file,
            lang=self.lang,
            source=self.source,
            title=self.title,
            version=self.version,
            extra=self.metadata,
        )


class CorpusManifest(BaseModel):
    """A parsed manifest."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    rows: tuple[ManifestRow, ...]


def load_corpus_manifest(path: Path) -> CorpusManifest:
    """Load a manifest.

    Raises:
        ManifestError: If the file is missing, is not valid JSON, has the wrong shape, or
            a row is invalid.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ManifestError(
            f"cannot read manifest {str(path)!r}: {exc}", context={"path": str(path)}
        ) from exc
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ManifestError(
            f"manifest is not valid JSON: {exc}", context={"path": str(path)}
        ) from exc
    if not isinstance(data, dict):
        raise ManifestError(
            "manifest top-level must be a JSON object",
            context={"path": str(path), "type": type(data).__name__},
        )
    files = data.get("files")
    if not isinstance(files, list):
        raise ManifestError("manifest must contain a 'files' array", context={"path": str(path)})

    rows: list[ManifestRow] = []
    seen: set[tuple[str, str | None]] = set()
    for i, entry in enumerate(files):
        context = {"path": str(path), "row_index": i}
        if not isinstance(entry, dict):
            raise ManifestError(f"manifest row {i} is not an object", context=context)
        missing = [key for key in _REQUIRED_ROW_KEYS if key not in entry]
        if missing:
            raise ManifestError(
                f"manifest row {i} missing required key(s): {', '.join(missing)}",
                context={**context, "missing": missing},
            )
        try:
            rows.append(ManifestRow.model_validate(entry))
        except ValidationError as exc:
            raise ManifestError(f"manifest row {i} is invalid: {exc}", context=context) from exc
        key = (rows[-1].doc_id, rows[-1].lang)
        if key in seen:
            raise ManifestError(
                f"manifest row {i} repeats the same doc_id and lang", context=context
            )
        seen.add(key)
    return CorpusManifest(rows=tuple(rows))


__all__ = ["CorpusManifest", "ManifestRow", "load_corpus_manifest"]
