"""What an embedding call returns."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class EmbeddingResult(BaseModel):
    """Vectors produced by an :class:`~fifty_rag.embed.protocol.Embedder`.

    Frozen value object. ``vectors`` is a tuple of equal-length float tuples;
    ``dim`` is that common length. The :meth:`model_post_init` invariant enforces
    that every vector has length ``dim`` (and, when ``vectors`` is non-empty, that
    ``dim`` matches the first vector) so a malformed backend response can never
    masquerade as a valid result. An empty ``vectors`` tuple is allowed (an empty
    input batch yields no vectors) and skips the per-vector check.

    Empty-batch ``dim`` contract: when ``vectors`` is empty, ``dim`` is NOT
    meaningful and callers MUST NOT rely on it. The field stays ``int`` (never
    ``None``) so the type is uniform, but the backends cannot know the model's true
    dimensionality without at least one vector, so they return a placeholder
    (currently ``dim=1``). Treat the dimension as known only when ``vectors`` is
    non-empty.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    vectors: tuple[tuple[float, ...], ...] = Field(
        description="One float-vector per input text, in input order."
    )
    dim: int = Field(gt=0, description="Embedding dimensionality; every vector has this length.")

    def model_post_init(self, _context: object) -> None:
        """Assert dimensional consistency the field checks cannot express.

        Every vector must have length ``dim``. This catches a backend that
        returns ragged vectors or a ``dim`` that disagrees with the payload —
        either of which would corrupt a fixed-dimension Chroma collection.
        """
        for i, vec in enumerate(self.vectors):
            if len(vec) != self.dim:
                raise ValueError(f"vector {i} has length {len(vec)} but dim is {self.dim}")


__all__ = ["EmbeddingResult"]
