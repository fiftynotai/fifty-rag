"""Search modes, context, written answers, scoring and async calls."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from fifty_rag import (
    Answer,
    ChatError,
    ChatModel,
    ChunkConfig,
    EvalCase,
    EvaluationError,
    FakeEmbedder,
    InMemoryStore,
    OpenAICompatibleChat,
    RagPipeline,
    VectorStore,
    evaluate,
    load_eval_cases,
)
from fifty_rag.answer import NO_ANSWER
from fifty_rag.embed import EmbeddingResult


class _Topics(FakeEmbedder):
    """Knows two meanings, so tests can tell meaning from words."""

    def embed_documents(self, texts: Any) -> EmbeddingResult:
        self.document_calls.append(list(texts))
        vectors = [(1.0, 0.1) if "money" in t or "cash" in t else (0.1, 1.0) for t in texts]
        return EmbeddingResult(vectors=tuple(vectors), dim=2)

    def embed_query(self, text: str) -> EmbeddingResult:
        return self.embed_documents([text])


@pytest.fixture
def rag(store: VectorStore) -> RagPipeline:
    rag = RagPipeline(embedder=_Topics(), store=store)
    rag.index_text("cash is returned after a month", doc_id="refunds")
    rag.index_text("error E-4012 means the disk is full", doc_id="errors")
    rag.index_text("the office opens at nine", doc_id="hours")
    return rag


def _ids(rag: RagPipeline, query: str, **options: Any) -> list[str]:
    return [c.citation.doc_id for c in rag.search(query, **options).chunks]


def test_modes(rag: RagPipeline) -> None:
    assert _ids(rag, "money back", mode="keyword") == []
    assert _ids(rag, "money back", k=1) == ["refunds"]
    assert _ids(rag, "what is E-4012", mode="keyword", k=1) == ["errors"]
    # By meaning alone this is as close to "hours" as to "errors".
    assert _ids(rag, "E-4012", k=1) == ["errors"]


def test_scores_say_how_a_hit_was_found(rag: RagPipeline) -> None:
    best = rag.search("E-4012").chunks[0]
    assert best.score > 0.9
    assert best.similarity == pytest.approx(1.0, abs=1e-6)
    vector = rag.search("money", mode="vector").chunks
    assert all(c.score == c.similarity for c in vector)
    keyword = rag.search("the disk", mode="keyword").chunks
    assert keyword[0].score == 1.0
    assert keyword[0].similarity is None


def test_threshold_uses_the_similarity(rag: RagPipeline) -> None:
    assert _ids(rag, "money office", threshold=0.9) == ["refunds"]
    with pytest.raises(ValueError, match="threshold"):
        rag.search("x", mode="keyword", threshold=0.5)


def test_bad_mode_and_context(rag: RagPipeline) -> None:
    with pytest.raises(ValueError, match="mode"):
        rag.search("x", mode="fuzzy")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="context"):
        rag.search("x", context=-1)


def test_headings_and_title_are_searchable(store: VectorStore) -> None:
    embedder = FakeEmbedder()
    rag = RagPipeline(embedder=embedder, store=store)
    rag.index_text("# Refunds\n\nPaid in a month.", doc_id="a", format="md", title="Policy")
    assert embedder.document_calls[0][0].startswith("Policy")
    hit = rag.search("policy", mode="keyword").chunks[0]
    assert "Policy" not in hit.text


def test_context_joins_neighbours_without_repeating_overlap(store: VectorStore) -> None:
    words = " ".join(f"word{i}" for i in range(100))
    config = ChunkConfig(target_chars=120, max_chars=150, overlap_chars=40)
    rag = RagPipeline(embedder=FakeEmbedder(), store=store, chunk_config=config)
    rag.index_text(words, doc_id="a", lang="en")
    rag.index_text(words, doc_id="b")
    hit = rag.search("word50", k=1, mode="keyword", where={"doc_id": "a"}, context=1).chunks[0]
    assert hit.context is not None
    assert hit.text in hit.context
    assert len(hit.context) > len(hit.text) * 1.5
    assert hit.context.replace("\n\n", " ") in words
    whole = rag.search("word50", k=1, mode="keyword", context=99).chunks[0].context
    assert whole is not None
    assert whole.replace("\n\n", " ") == words
    assert rag.search("word50", k=1).chunks[0].context is None


# --- written answers ----------------------------------------------------------


class _Chat:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.seen.append((system, user))
        return self.reply


def _asking(reply: str) -> tuple[RagPipeline, _Chat]:
    chat = _Chat(reply)
    assert isinstance(chat, ChatModel)
    rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore(), chat=chat)
    rag.index_text("# Refunds\n\nPaid in 30 days.", doc_id="a.md", format="md")
    rag.index_text("Refunds need a receipt.", doc_id="b.txt")
    return rag, chat


def test_ask() -> None:
    rag, chat = _asking("30 days [1], with a receipt [2, 1]. See [9].")
    answer = rag.ask("when are refunds paid?")
    assert answer.answered
    assert [s.number for s in answer.sources] == [1, 2]
    assert answer.sources[0].chunk == answer.passages[0]
    system, user = chat.seen[0]
    assert "only the numbered passages" in system
    assert "Paid in 30 days." in user
    assert "a.md > Refunds" in user
    assert user.endswith("Question: when are refunds paid?")


def test_ask_without_support() -> None:
    rag, chat = _asking(NO_ANSWER)
    assert not rag.ask("who won?").answered
    answer = rag.ask("who won?", where={"team": "none"})
    assert answer == Answer(question="who won?", text=NO_ANSWER)
    assert len(chat.seen) == 1  # nothing found: the model is not called


def test_ask_needs_a_chat_model(rag: RagPipeline) -> None:
    with pytest.raises(ValueError, match="chat"):
        rag.ask("x")


def _chat(*responses: httpx.Response | Exception, **options: Any) -> OpenAICompatibleChat:
    queue = list(responses)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer sk-hidden"
        body = json.loads(request.content)
        assert body["messages"][1] == {"role": "user", "content": "hi"}
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    return OpenAICompatibleChat(
        api_key="sk-hidden",
        base_url="http://test/v1/",
        model="m",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        **options,
    )


def _reply(content: object) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_chat_retries_and_replies(waits: list[float]) -> None:
    chat = _chat(httpx.Response(429, headers={"retry-after": "7"}), _reply(" hello "))
    assert chat.complete("s", "hi") == "hello"
    assert waits == [7.0]
    assert "sk-hidden" not in repr(chat)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        _reply(None),
        _reply(" "),
        httpx.ConnectError("down"),
    ],
)
def test_chat_errors(response: httpx.Response | Exception) -> None:
    with pytest.raises(ChatError) as error:
        _chat(response, max_retries=0).complete("s", "hi")
    assert "sk-hidden" not in repr(error.value)


# --- scoring --------------------------------------------------------------------


def test_evaluate(rag: RagPipeline, tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        '[{"question": "E-4012", "doc_ids": ["errors"]},'
        ' {"question": "money", "doc_ids": ["refunds", "gone"]},'
        ' {"question": "the office", "doc_ids": ["nowhere"], "where": {"doc_id": "hours"}}]'
    )
    cases = load_eval_cases(path)
    report = evaluate(rag, cases, k=1)
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.recall == pytest.approx(0.5)
    assert report.mrr == pytest.approx(2 / 3)
    assert [m.case.question for m in report.misses] == ["the office"]
    assert report.misses[0].found == ("hours",)
    assert str(report) == "hit rate 0.67, recall 0.50, MRR 0.67 (3 questions, k=1)"
    assert evaluate(rag, cases, k=1, mode="keyword").hit_rate == pytest.approx(1 / 3)


def test_rank_counts_documents_not_chunks(store: VectorStore) -> None:
    rag = RagPipeline(embedder=FakeEmbedder(), store=store)
    rag.index_text("# A\n\napple pie\n\n# B\n\napple pie", doc_id="x", format="md")
    rag.index_text("apple and many other unrelated words", doc_id="y")
    report = evaluate(rag, [EvalCase(question="apple pie", doc_ids=("y",))])
    assert report.outcomes[0].found == ("x", "y")
    assert report.mrr == 0.5


def test_bad_cases(rag: RagPipeline, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no cases"):
        evaluate(rag, [])
    path = tmp_path / "cases.json"
    for text in ("nope", '[{"question": "x"}]', '[{"question": "x", "doc_ids": []}]'):
        path.write_text(text)
        with pytest.raises(EvaluationError):
            load_eval_cases(path)
    with pytest.raises(EvaluationError):
        load_eval_cases(tmp_path / "missing.json")


# --- async -------------------------------------------------------------------------


async def test_async_calls(store: VectorStore, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("apples")
    rag = RagPipeline(embedder=FakeEmbedder(), store=store, chat=_Chat("yes [1]"))
    assert (await rag.aindex(tmp_path)).documents == 1
    await asyncio.gather(*(rag.aindex_text(f"text {i}", doc_id=str(i)) for i in range(8)))
    results = await asyncio.gather(*(rag.asearch(f"text {i}", k=1) for i in range(8)))
    assert [r.chunks[0].citation.doc_id for r in results] == [str(i) for i in range(8)]
    assert (await rag.aask("apples?")).answered
    assert await rag.adelete("a.txt") == 1
