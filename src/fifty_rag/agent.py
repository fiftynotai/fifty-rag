"""A ready-made search tool for ``fifty-agent-sdk`` agents.

Requires the ``agent`` extra: ``pip install 'fifty-rag[agent]'``.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from fifty_rag.pipeline import RagPipeline
from fifty_rag.retrieve.retriever import SearchMode
from fifty_rag.store.filters import Where

if TYPE_CHECKING:
    from fifty_agent_sdk import Tool

_DESCRIPTION = (
    "Search the document collection. Returns the most relevant passages with their source. "
    "Use it before answering questions the documents may cover, and cite the source."
)


def search_tool(
    rag: RagPipeline,
    *,
    name: str = "search_documents",
    description: str = _DESCRIPTION,
    k: int = 5,
    where: Where | None = None,
    threshold: float | None = None,
    mode: SearchMode = "hybrid",
    context: int = 0,
) -> Tool:
    """Build a tool that lets an agent search ``rag``. Register it like any other tool.

    The model chooses only the query. ``where`` is fixed by you and never shown to the
    model, so it can keep one customer's agent out of another customer's documents.

    Raises:
        ImportError: If ``fifty-agent-sdk`` is not installed.
    """
    try:
        from fifty_agent_sdk import tool
    except ImportError as exc:
        raise ImportError(
            "search_tool needs fifty-agent-sdk: pip install 'fifty-rag[agent]'"
        ) from exc

    @tool(name=name, description=description)
    async def search(query: str) -> dict[str, Any]:
        # The pipeline is synchronous; a thread keeps the agent's event loop free.
        result = await asyncio.to_thread(
            rag.search, query, k=k, where=where, threshold=threshold, mode=mode, context=context
        )
        return {
            "results": [
                {
                    "text": hit.context or hit.text,
                    "document": hit.citation.title or hit.citation.file or hit.citation.doc_id,
                    "source": hit.citation.source,
                    "section": " > ".join(hit.citation.heading_path) or None,
                    "pages": list(hit.citation.page_numbers),
                    "score": round(hit.score, 3),
                }
                for hit in result.chunks
            ]
        }

    return search


__all__ = ["search_tool"]
