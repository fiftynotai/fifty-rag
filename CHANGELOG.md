# Changelog

All notable changes to `fifty-rag` are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

First public version, 0.2.0.

### Added
- `RagPipeline`: index a file, a folder or plain text, search it, answer questions from it,
  delete from it. Every slow method has an async version.
- Loading of PDF, Word, PowerPoint, Excel (`excel` extra), OpenDocument, EPUB, HTML, email,
  CSV, JSON, Markdown and text files, with an optional JSON manifest. Your own `loaders` add
  more types.
- OCR for scanned PDF pages and images: on your own machine with Tesseract by default, or
  with `GeminiOCR`, `OpenAICompatibleOCR` or any function when you pass one.
- Chunking along headings, with long sections cut between paragraphs, lines or sentences.
  Code and tables stay whole when they fit. English and Arabic section markers are
  recognized in PDF, text and unstyled Word files.
- A `Chunker` interface, with five more chunkers: `FixedSizeChunker`, `PageChunker`,
  `RecordChunker`, `SmallToBigChunker` and `SemanticChunker`. Use your own class or function
  for all files or per file type.
- Embedding through the Gemini API or any OpenAI-compatible endpoint, plus an offline
  `FakeEmbedder`. Titles and headings are embedded with the text.
- Four stores behind one `VectorStore` interface: `InMemoryStore`, `ChromaStore`,
  `PostgresStore` (pgvector) and `QdrantStore`.
- Hybrid search: meaning and keywords combined, or either one alone.
- Indexing a folder again skips unchanged files, and `remove_missing=True` deletes the
  documents whose file is gone.
- Failed calls to model APIs are tried again when the server is busy or unreachable.
- Metadata filters, a similarity threshold, neighbouring text around a hit, and citations
  with document, headings and pages.
- `ask()`: answers written by any chat model, with numbered sources.
- `evaluate()`: scores a search setup against questions with known answers.
- Optional reranking by any OpenAI-compatible chat model. If it fails, the search still
  answers with the original ranking.
- `fifty_rag.agent.search_tool`: a search tool for `fifty-agent-sdk` agents (`agent` extra).
