# Changelog

All notable changes to `fifty-rag` are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

First version, 0.1.0.

### Added
- `RagPipeline`: index a file, a folder or plain text, search it, delete from it.
- Loading of PDF, DOCX, TXT and Markdown files, with an optional JSON manifest.
- Chunking along headings, with a size-based fallback. English and Arabic section markers
  are recognized in PDF, DOCX and TXT files.
- Embedding through the Gemini API or any OpenAI-compatible endpoint, plus an offline
  `FakeEmbedder`.
- The `VectorStore` interface with two stores: `InMemoryStore` and `ChromaStore`
  (`chroma` extra).
- Metadata filters, scores in `[0, 1]`, and citations with document, headings and pages.
- Optional reranking by any OpenAI-compatible chat model. If it fails, the search still
  answers with the original ranking.
- `fifty_rag.agent.search_tool`: a search tool for `fifty-agent-sdk` agents (`agent` extra).
