"""The search tool for fifty-agent-sdk."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from fifty_rag import FakeEmbedder, InMemoryStore, RagPipeline
from fifty_rag.agent import search_tool


@pytest.fixture
def rag() -> RagPipeline:
    rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore())
    rag.index_text("# Refunds\n\nPaid in 30 days", doc_id="a", format="md", metadata={"t": 1})
    rag.index_text("Paid never", doc_id="b", metadata={"t": 2})
    return rag


async def test_tool_searches_with_the_fixed_filter(rag: RagPipeline) -> None:
    pytest.importorskip("fifty_agent_sdk")
    tool = search_tool(rag, name="lookup", where={"t": 1})
    assert tool.name == "lookup"
    assert set(tool.schema.properties) == {"query"}
    result = await tool.invoke({"query": "paid"})
    assert not result.is_error
    assert "Paid in 30 days" in str(result)
    assert "Paid never" not in str(result)


def test_missing_sdk_says_how_to_install(rag: RagPipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def no_sdk(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fifty_agent_sdk":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sdk)
    with pytest.raises(ImportError, match=r"fifty-rag\[agent\]"):
        search_tool(rag)
