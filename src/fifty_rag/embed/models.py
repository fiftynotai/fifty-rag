"""Models for embedding: results and backend configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

Backend = Literal["gemini", "openai"]
"""Which embedder :func:`~fifty_rag.embed.build_embedder` builds."""

QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
"""Query prefix recommended for Qwen3-Embedding models. Pass it as ``query_instruction``."""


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


class EmbedderConfig(BaseModel):
    """Settings for :func:`~fifty_rag.embed.build_embedder`.

    The library never reads environment variables: pass the key in. It is a
    :class:`~pydantic.SecretStr`, so it is hidden in ``repr`` and logs.
    """

    model_config = ConfigDict(extra="forbid")

    backend: Backend = Field(default="gemini", description="Which embedding backend to build.")
    api_key: SecretStr = Field(description="Provider API key (redacted in repr/logs).")
    base_url: str | None = Field(
        default=None,
        description="Backend base URL; None = Gemini public default. Required for the OpenAI backend.",
    )
    model: str = Field(
        default="gemini-embedding-2",
        description="Embedding model id (Gemini default; the local model id for the OpenAI backend).",
    )
    query_instruction: str | None = Field(
        default=None,
        description=(
            "Text put before queries (never documents) by the 'openai' backend, for models that "
            "expect one, e.g. QWEN3_QUERY_INSTRUCTION. Ignored by the Gemini backend."
        ),
    )
    timeout: float = Field(default=60.0, gt=0, description="Per-request HTTP timeout (seconds).")


__all__ = ["QWEN3_QUERY_INSTRUCTION", "Backend", "EmbedderConfig", "EmbeddingResult"]
