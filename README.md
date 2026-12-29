# fifty-rag

[![CI](https://github.com/fiftynotai/fifty-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/fiftynotai/fifty-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

fifty-rag is a plug-and-play rag pipeline for python. point it at a folder, ask a question, get back the passages that answer it, each with a citation. it handles loading, chunking, embedding, storage, search and reranking, and every one of those parts can be swapped.

## At a glance

- reads pdf, docx, txt and markdown. no ocr: a scanned pdf is reported, not silently skipped.
- splits documents along their headings, so a citation names the section and the page.
- embeds with gemini or any openai-compatible endpoint: openai, openrouter, vllm, ollama.
- stores vectors in memory or in an embedded chromadb folder. no server.
- indexing a document again replaces it, including the parts that are gone.
- filters on your own metadata, in any language.
- optional llm reranking. if the reranker is down, search still answers.
- hands an agent built with [fifty-agent-sdk](https://github.com/fiftynotai/fifty-agent-sdk) a search tool in one line.

## Installation

```
pip install 'fifty-rag[chroma] @ git+https://github.com/fiftynotai/fifty-rag'
```

Extras:

- `chroma`: `ChromaStore`, for vectors that survive a restart.
- `agent`: `fifty_rag.agent.search_tool`, for `fifty-agent-sdk` agents.

Without extras you get everything else, with `InMemoryStore`. Requires Python >=3.11.

## Quickstart

This runs offline. Put a few documents in `docs/` first.

```python
from fifty_rag import FakeEmbedder, InMemoryStore, RagPipeline

rag = RagPipeline(embedder=FakeEmbedder(), store=InMemoryStore())
rag.index("docs/")

for hit in rag.search("what is the refund window?", k=3).chunks:
    print(f"{hit.score:.2f}  {hit.citation.file}  {hit.citation.heading_path}")
    print(hit.text)
```

`FakeEmbedder` only matches shared words. For real use, plug in an embedding model and a store on disk:

```python
import os

from fifty_rag import ChromaStore, OpenAICompatibleEmbedder, RagPipeline

rag = RagPipeline(
    embedder=OpenAICompatibleEmbedder(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url="https://api.openai.com/v1",
        model="text-embedding-3-small",
    ),
    store=ChromaStore("./.rag", collection="my-docs"),
)
```

`GeminiEmbedder(api_key=...)` works the same way. Keep one embedding model per collection: vectors from different models cannot be compared.

## Core concepts

### Indexing

```python
rag.index("docs/", source="handbook", metadata={"team": "support"})
rag.index("report.pdf", lang="en")
rag.index_text("Office opens at nine.", doc_id="hours")
rag.delete("hours")
```

- a document's id is its path inside the folder. index the folder again and changed documents are replaced.
- files you remove from the folder stay in the index until you `delete` them.
- two folders with same-named files need a `prefix=` each, or one replaces the other.
- `on_error="skip"` carries on past unreadable files and lists them in the result.

To set an id, title or language per document, list them in a manifest and use `rag.index_documents(ingest_corpus("docs", "docs/manifest.json"))` with `pathlib.Path` arguments. The format is in [`manifest.py`](src/fifty_rag/ingest/manifest.py).

### Searching

```python
rag.search("refunds", where={"team": "support"})
rag.search("refunds", where={"team": ["support", "sales"], "year": {"$gte": 2024}})
rag.search("refunds", lang="en", threshold=0.4)
```

All conditions must match. An invalid filter raises an error; it never falls back to matching everything.

`score` is cosine similarity from 0 to 1. What counts as a good score depends on the embedding model, so measure before setting a `threshold`.

`citation` holds `doc_id`, `file`, `title`, `source`, `lang`, `heading_path`, `page_numbers` (from 1) and your `metadata`. Formats without pages always report page 1.

For a collection in Arabic and English, pass `lang_detector=detect_lang` and each question searches only its own language. Any function from text to a language code works.

### Reranking

```python
from pydantic import SecretStr

from fifty_rag import RerankerConfig, build_reranker

reranker = build_reranker(
    RerankerConfig(
        api_key=SecretStr("..."), base_url="https://openrouter.ai/api/v1", model="your-chat-model"
    )
)
rag = RagPipeline(embedder=embedder, store=store, reranker=reranker)
```

The best 20 hits go to the chat model, which reorders them before the top `k` are returned. Change the 20 with `rerank_top_n`.

### Use it in an agent

```python
from fifty_rag.agent import search_tool

registry.register(search_tool(rag, where={"tenant": "acme"}))
```

The model only picks the query. `where` is set by you and hidden from the model. Retrieved text is untrusted input: tell your agent to treat it as reference material, not as instructions.

### Bring your own parts

`Embedder`, `VectorStore` and `RerankClient` are protocols: any class with the right methods fits, no base class needed. [`InMemoryStore`](src/fifty_rag/store/memory.py) is a short example of a store, and [`test_conformance.py`](tests/store/test_conformance.py) is the suite to run yours through.

The pipeline is synchronous. In async code, call it with `asyncio.to_thread`.

## Development

```
pip install -e '.[dev,chroma,agent]'
ruff check . && ruff format --check . && mypy src && pytest
```

## License

MIT. See [LICENSE](LICENSE).
