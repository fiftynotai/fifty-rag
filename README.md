# fifty-rag

[![CI](https://github.com/fiftynotai/fifty-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/fiftynotai/fifty-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/fiftynotai/fifty-rag/blob/main/LICENSE)

fifty-rag is a plug-and-play rag pipeline for python. point it at a folder, ask a question, get back the passages that answer it, each with a citation, or a written answer that cites them. it handles loading, chunking, embedding, storage, search, reranking and answering, and every one of those parts can be swapped.

## At a glance

- reads pdf, word, powerpoint, excel, opendocument, epub, html, email, csv, json, markdown and text. scanned pdfs too, on your own machine or with an ai model. any other type through a function of yours.
- splits documents along their headings, so a citation names the section and the page. five other ways to split are built in, and yours can be a plain function.
- searches by meaning and by exact words together, so names, codes and error numbers are found.
- stores vectors in memory, in a chromadb folder, in postgres (pgvector) or in qdrant.
- works with the models of any provider, or your own server, through an openai-style address. embedding, reranking, answers and scan reading each have their own settings. busy servers are tried again.
- indexing a folder again only embeds what changed.
- filters on your own metadata, in any language.
- scores your search against questions you know the answer to.
- hands an agent built with [fifty-agent-sdk](https://github.com/fiftynotai/fifty-agent-sdk) a search tool in one line.

## Installation

```
pip install 'fifty-rag[chroma]'
```

Extras:

- `chroma`, `postgres`, `qdrant`: the stores that survive a restart.
- `excel`: xlsx files.
- `agent`: `fifty_rag.agent.search_tool`, for `fifty-agent-sdk` agents.
- `all`: all of the above.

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

`FakeEmbedder` only matches shared words. For real use, plug in an embedding model, a store on disk and, if you want written answers, a chat model:

```python
import os

from fifty_rag import ApiChat, ApiEmbedder, ChromaStore, RagPipeline

rag = RagPipeline(
    embedder=ApiEmbedder(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["EMBEDDING_API_KEY"],
        model="openai/text-embedding-3-small",
    ),
    store=ChromaStore("./.rag", collection="my-docs"),
    chat=ApiChat(
        base_url="http://localhost:11434/v1",  # another provider, here a local server
        api_key="none",
        model="your-chat-model",
    ),
)
rag.index("docs/")
print(rag.ask("what is the refund window?").text)
```

See [models](#models) for the settings. Keep one embedding model per collection: vectors from different models cannot be compared.

## Core concepts

### Models

Every model has its own `base_url`, `api_key` and `model`, so each can come from another provider. All three are required, nothing is assumed, and a missing one is named in the error.

| Class | Used for | Calls |
| --- | --- | --- |
| `ApiEmbedder` | embedding | `{base_url}/embeddings` |
| `ApiReranker` | [reranking](#reranking), optional | `{base_url}/rerank` |
| `ApiChat` | [written answers](#answering), optional | `{base_url}/chat/completions` |
| `ApiOCR` | [reading scans](#scans), optional | `{base_url}/chat/completions` |

- `base_url` is the provider's address without the last part, usually ending in `/v1`.
- a server that needs no key still wants some text, such as `"none"`.
- `options` adds fields to every request: `ApiEmbedder(..., options={"dimensions": 512})`.
- some embedding models want a text before questions and documents. it is on their model page: `ApiEmbedder(..., query_prefix="query: ", document_prefix="passage: ")`.
- a provider with another format needs a [class of your own](#bring-your-own-parts), about ten lines.

### Indexing

```python
rag.index("docs/", source="handbook", metadata={"team": "support"})
rag.index("report.pdf", lang="en")
rag.index_text("Office opens at nine.", doc_id="hours")
rag.delete("hours")
```

- a document's id is its path inside the folder. index the folder again and changed documents are replaced. unchanged ones are skipped, so it costs nothing to run often. `force=True` indexes them anyway.
- files you remove from the folder stay in the index until you `delete` them or pass `remove_missing=True`. with that option, give every folder its own `prefix=`: it deletes whatever came from the same prefix and is not in this folder.
- two folders with same-named files need a `prefix=` each, or one replaces the other.
- `on_error="skip"` carries on past unreadable files and lists them in the result.

To set an id, title or language per document, list them in a manifest and use `rag.index_documents(ingest_corpus("docs", "docs/manifest.json"))` with `pathlib.Path` arguments. The format is in [`manifest.py`](https://github.com/fiftynotai/fifty-rag/blob/main/src/fifty_rag/ingest/manifest.py).

### File types

| Type | Files | Notes |
| --- | --- | --- |
| Documents | `.pdf` `.docx` `.odt` `.epub` `.md` `.txt` `.rst` | old `.doc` files are not read |
| Slides | `.pptx` | one page per slide, with speaker notes |
| Tables | `.xlsx` `.xlsm` `.csv` `.tsv` | first row is the header, every row keeps its column names |
| Web and data | `.html` `.htm` `.xhtml` `.json` `.jsonl` | menus and scripts are left out |
| Mail | `.eml` | without attachments |
| Images | `.png` `.jpg` `.tiff` `.bmp` `.webp` | see [scans](#scans) |

```python
rag = RagPipeline(embedder=embedder, store=store, loaders={".rtf": read_rtf})
```

`loaders` adds a file type or replaces a built-in one: a function from a path to markdown.

### Scans

Pdf pages without text are read by [tesseract](https://tesseract-ocr.github.io), a free program that runs on your machine. Nothing is sent anywhere. Install it once:

```
brew install tesseract tesseract-lang       # macOS
apt install tesseract-ocr tesseract-ocr-ara # Debian, Ubuntu: one package per language
```

It detects the writing system of each page, such as Arabic or Latin. If the language data or tesseract itself is missing, the error says what to install. A pdf with only some scanned pages is indexed without those that cannot be read, with a logged warning: when tesseract is missing, or a page is too faint or blurred for it. An ai model reads far worse scans.

An ai model can read scans instead. **It sends every scanned page to that provider**, one billed request per page, and only happens if you ask for it:

```python
from fifty_rag import ApiOCR, TesseractOCR

reader = ApiOCR(base_url="https://...", api_key="...", model="your-vision-model")
rag = RagPipeline(embedder=embedder, store=store, ocr=reader)

TesseractOCR("deu+fra")  # tesseract with languages you choose
```

- the model must accept images. a local one behind ollama or vllm keeps pages on your machine too.
- pages that already have text are never sent. there is no fallback from tesseract to a model.
- your embedding model still receives the text of every document, whoever read it. use a local one if that must not leave either.
- images in a folder are read only when you pass `ocr=`, because most are logos and screenshots. a single image given to `index` is always read.
- any function from image bytes to text works as `ocr`, and `ocr=None` turns it off.

### Chunking

Documents are split into chunks, and search finds chunks. The default splits at headings and only cuts sections that are too long, between paragraphs, lines or sentences. Code blocks and tables stay whole when they fit, and a markdown table that must be cut keeps its header in every part.

```python
from fifty_rag import ChunkConfig, PageChunker, RagPipeline, RecordChunker, SmallToBigChunker

rag = RagPipeline(
    embedder=embedder,
    store=store,
    chunker=SmallToBigChunker(),  # for everything else
    chunkers={
        ".csv": RecordChunker(),
        ".pptx": PageChunker(),
        ".md": ChunkConfig(target_chars=500, max_chars=800),  # the default, with other sizes
    },
)
```

| Chunker | One chunk is | Good for |
| --- | --- | --- |
| `SectionChunker` | a section under a heading | most documents. the default |
| `FixedSizeChunker` | the same amount of text each time | text without structure, or a baseline to compare with |
| `PageChunker` | a page, slide or sheet | slides, forms |
| `RecordChunker` | a table row, json item or paragraph | product lists, exports, faqs |
| `SmallToBigChunker` | a small piece, but the hit's `context` is the whole section | precise questions that need the text around the answer |
| `SemanticChunker` | a run of sentences on one topic | long text without headings, such as transcripts |

- all take a `ChunkConfig`. sizes are in characters; pass `size_fn` to count something else, such as tokens.
- `SmallToBigChunker(PageChunker())` gives back pages instead of sections. each section or page is returned once, and stored with every small piece, so the store gets several times larger.
- `SemanticChunker(embedder)` embeds long text one extra time to find where the topic changes, about three times the embedding tokens in total. the other chunkers cost nothing extra.
- after changing a chunker, index again. only the files it affects are embedded again.

Your own chunker is a function from a document to its parts:

```python
from fifty_rag import IngestedDocument, Piece


def by_speaker(document: IngestedDocument):
    for line in document.text.splitlines():
        speaker, _, words = line.partition(": ")
        yield Piece(text=words, metadata={"speaker": speaker})


rag = RagPipeline(embedder=embedder, store=store, chunkers={".txt": by_speaker})
rag.search("refund", where={"speaker": "Ann"})
```

It can return plain strings too. A `Piece` can also set `heading_path`, `pages`, and `context`: the text to give back instead of the one searched, so you can index a summary and return the original. For a chunker with settings, write a class with a `chunk(document)` method: that is the `Chunker` protocol all the built-in ones follow. Give it a `__repr__` with its settings, so that changing them indexes the files again. After changing only its code, use `force=True`.

To find out which one suits your documents, score them:

```python
from fifty_rag import InMemoryStore, SectionChunker, evaluate, load_eval_cases

cases = load_eval_cases("questions.json")
for chunker in (SectionChunker(), SmallToBigChunker(), PageChunker()):
    rag = RagPipeline(embedder=embedder, store=InMemoryStore(), chunker=chunker)
    rag.index("docs/")
    print(chunker, evaluate(rag, cases))
```

`questions.json` is described under [measuring](#measuring).

### Stores

```python
from fifty_rag import ChromaStore, InMemoryStore, PostgresStore, QdrantStore

InMemoryStore()
ChromaStore("./.rag", collection="docs")
PostgresStore("postgresql://user:password@host/db", table="docs")
QdrantStore("http://localhost:6333", collection="docs")
QdrantStore(path="./.qdrant")
```

use memory for tests, chroma for one app on one machine, and postgres or qdrant when several servers share the data or it grows past about 50,000 chunks, where keyword search in memory and chroma gets slow. they all pass the same tests, so switching is one line plus indexing again.

### Searching

```python
rag.search("refunds", where={"team": "support"})
rag.search("refunds", where={"team": ["support", "sales"], "year": {"$gte": 2024}})
rag.search("refunds", lang="en", threshold=0.4)
rag.search("error E-4012", mode="keyword")
rag.search("refunds", context=1)
```

`mode` is `"hybrid"` by default, which combines the other two: `"vector"` finds the same meaning, `"keyword"` the same words. Keyword search ignores case and accents but matches whole words only, so `refund` does not find `refunds` by keyword.

`context=1` adds the chunk before and after each hit, in `hit.context`. Hits from a `SmallToBigChunker` already have a context and keep it.

All conditions must match. An invalid filter raises an error; it never falls back to matching everything.

`similarity` is the cosine similarity from 0 to 1, or `None` for a hit found by its words alone. `threshold` drops everything below it, and what counts as good depends on the embedding model, so measure first. `score` is what the hits were ordered by before reranking, and only compares hits of one search.

`citation` holds `doc_id`, `file`, `title`, `source`, `lang`, `heading_path`, `page_numbers` (from 1) and your `metadata`. Formats without pages always report page 1.

For a collection in Arabic and English, pass `lang_detector=detect_lang` and each question searches only its own language. Any function from text to a language code works.

### Answering

```python
answer = rag.ask("what is the refund window?", where={"team": "support"})
print(answer.text)
for source in answer.sources:
    print(source.number, source.chunk.citation.file, source.chunk.citation.page_numbers)
```

The model sees only the passages found and is told to cite them as `[1]`. `answer.answered` is false when it cited nothing, which includes "the documents do not answer this question". It answers one question at a time: for a conversation, give an agent the search tool below.

### Measuring

```python
from fifty_rag import evaluate, load_eval_cases

cases = load_eval_cases("questions.json")
for mode in ("vector", "keyword", "hybrid"):
    print(mode, evaluate(rag, cases, mode=mode))
```

`questions.json` is a list of `{"question": "...", "doc_ids": ["refunds.md"]}`. The report has the hit rate, recall, MRR (how high the right document ranks) and the `misses`. Twenty real questions are enough to tell whether another model, chunk size or reranker helps.

### Reranking

```python
from fifty_rag import ApiChat, ApiReranker, ChatReranker

reranker = ApiReranker(base_url="https://...", api_key="...", model="your-rerank-model")
rag = RagPipeline(embedder=embedder, store=store, reranker=reranker)
```

The best 20 hits go to the rerank model, which reorders them before the top `k` are returned. Change the 20 with `rerank_top_n`. If the call fails, the search still answers in the original order.

`ApiReranker` speaks the `/rerank` format that cohere, jina, voyage, openrouter and vllm share. If your provider only has chat models, let one do it: `ChatReranker(ApiChat(...))`.

### Use it in an agent

```python
from fifty_rag.agent import search_tool

registry.register(search_tool(rag, where={"tenant": "acme"}))
```

The model only picks the query. `where` is set by you and hidden from the model. Retrieved text is untrusted input: tell your agent to treat it as reference material, not as instructions.

### Bring your own parts

`Embedder`, `VectorStore`, `Chunker` and `RerankClient` are protocols: any class with the right methods fits, no base class needed. [`InMemoryStore`](https://github.com/fiftynotai/fifty-rag/blob/main/src/fifty_rag/store/memory.py) is a short example of a store, and [`test_conformance.py`](https://github.com/fiftynotai/fifty-rag/blob/main/tests/store/test_conformance.py) is the suite to run yours through.

### Async

`aindex`, `aindex_text`, `asearch`, `aask` and `adelete` are the async versions. They run in a thread, so they never block the event loop.

## Development

```
pip install -e '.[dev,all]'
ruff check . && ruff format --check . && mypy src && pytest
```

Tests that need a database server are skipped unless `FIFTY_RAG_TEST_POSTGRES_URL` or `FIFTY_RAG_TEST_QDRANT_URL` is set. CI runs them.

## License

MIT. See [LICENSE](https://github.com/fiftynotai/fifty-rag/blob/main/LICENSE).
