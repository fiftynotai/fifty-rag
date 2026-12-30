"""The built-in chunkers. All of them implement :class:`~fifty_rag.chunk.protocol.Chunker`."""

from __future__ import annotations

import math
from bisect import bisect
from collections.abc import Iterable, Iterator, Sequence
from itertools import pairwise
from operator import mul
from typing import Final

from fifty_rag.chunk.models import ChunkConfig
from fifty_rag.chunk.protocol import Chunker, Piece
from fifty_rag.chunk.recursive import (
    CLAUSE,
    LINE,
    PARAGRAPH,
    SENTENCE,
    WORD,
    Span,
    break_up,
    find_blocks,
    recursive_split,
    trim,
)
from fifty_rag.chunk.structure import detect_markdown_segments, detect_segments
from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import EmbeddingBackendError
from fifty_rag.ingest.models import IngestedDocument

_EMBED_BATCH: Final[int] = 100


def _split(text: str, config: ChunkConfig) -> list[str]:
    return recursive_split(
        text,
        target_chars=config.target_chars,
        max_chars=config.max_chars,
        overlap_chars=config.overlap_chars,
        size_fn=config.size_fn,
    )


def _sections(document: IngestedDocument) -> Iterator[tuple[int, tuple[str, ...], str]]:
    """Yield ``(page, heading_path, text)`` for every section of every page."""
    detect = detect_markdown_segments if document.markdown else detect_segments
    for page in document.pages:
        if page.text.strip():
            for heading_path, text in detect(page.text):
                yield page.index, heading_path, text


class SectionChunker:
    """The default: one chunk per section, and long sections split where it hurts least.

    Formats that mark their headings are split at them. PDF, plain text and unstyled DOCX
    files are split at numbered or labelled section lines (see :mod:`fifty_rag.chunk.structure`).
    Pages are never merged, so each chunk cites one exact page.
    """

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self._config = config or ChunkConfig()

    def __repr__(self) -> str:
        return f"SectionChunker({self._config!r})"

    def chunk(self, document: IngestedDocument) -> Iterable[Piece]:
        """Split ``document`` along its headings."""
        for page, heading_path, section in _sections(document):
            for text in _split(section, self._config):
                yield Piece(text=text, heading_path=heading_path, pages=(page,))


class FixedSizeChunker:
    """Chunks of about ``target_chars`` each, cut between words. Headings and pages are ignored.

    For text without usable structure, or as a baseline to compare with.
    """

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self._config = config or ChunkConfig()

    def __repr__(self) -> str:
        return f"FixedSizeChunker({self._config!r})"

    def chunk(self, document: IngestedDocument) -> Iterable[Piece]:
        """Split ``document`` into even parts."""
        config = self._config
        text, size_fn = document.text, config.size_fn
        if size_fn(text) <= config.target_chars:
            yield Piece(text=text)
            return
        for piece in recursive_split(
            text,
            target_chars=config.target_chars,
            max_chars=config.target_chars,
            overlap_chars=config.overlap_chars,
            size_fn=size_fn,
            levels=(WORD,),
        ):
            yield Piece(text=piece)


class PageChunker:
    """One chunk per page, slide or sheet. A page over ``max_chars`` is split.

    For slides, forms and other documents where a page is one thing. The default sizes are
    larger than elsewhere (3,000 and 4,000), to keep most pages whole.
    """

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self._config = config or ChunkConfig(target_chars=3000, max_chars=4000)

    def __repr__(self) -> str:
        return f"PageChunker({self._config!r})"

    def chunk(self, document: IngestedDocument) -> Iterable[Piece]:
        """Split ``document`` at its pages."""
        for page in document.pages:
            for text in _split(page.text, self._config):
                yield Piece(text=text, pages=(page.index,))


class RecordChunker:
    """One chunk per record: a row of a table, an item of a JSON list, or else a paragraph.

    For product lists, exports, and questions with answers. A record over ``max_chars`` is
    split.
    """

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self._config = config or ChunkConfig()

    def __repr__(self) -> str:
        return f"RecordChunker({self._config!r})"

    def chunk(self, document: IngestedDocument) -> Iterable[Piece]:
        """Split ``document`` into its records."""
        sections: list[tuple[int, tuple[str, ...], str]]
        level = LINE if document.ext in ("csv", "xlsx") else PARAGRAPH
        if document.ext in ("csv", "json", "jsonl"):  # "Section: A" is a value here
            sections = [(p.index, (), p.text) for p in document.pages]
        else:
            sections = [*_sections(document)]
        for page, heading_path, section in sections:
            text = section
            if document.markdown and heading_path:
                text = section.partition("\n")[2]  # the heading is in heading_path
            code = [(b.start, b.end) for b in find_blocks(text)] if level is PARAGRAPH else []
            position = 0
            for start, end in [*code, (len(text), len(text))]:
                spans = [*break_up(text, (position, start), (level,), lambda _: False)]
                for span in [*spans, (start, end)]:
                    for record in _split(text[slice(*span)], self._config):
                        yield Piece(text=record, heading_path=heading_path, pages=(page,))
                position = end


class SmallToBigChunker:
    """Searches small pieces but gives back the larger text around them.

    A small piece matches a precise question better, and the larger text has what is needed
    to answer it. Hits have the small piece in ``text`` and the larger text in ``context``,
    and each larger text is returned once. It is stored with every small piece, which takes
    several times the space.

    Args:
        big: The chunker that makes the larger texts. By default sections of up to 3,000
            characters; ``PageChunker()`` gives back whole pages.
        small: Sizes of the pieces to search.
    """

    def __init__(self, big: Chunker | None = None, *, small: ChunkConfig | None = None) -> None:
        self._big = big or SectionChunker(
            ChunkConfig(target_chars=2000, max_chars=3000, overlap_chars=0)
        )
        self._small = small or ChunkConfig(target_chars=300, max_chars=400, overlap_chars=0)

    def __repr__(self) -> str:
        return f"SmallToBigChunker({self._big!r}, small={self._small!r})"

    def chunk(self, document: IngestedDocument) -> Iterable[Piece]:
        """Split the larger texts of ``document`` into small pieces."""
        for item in self._big.chunk(document):
            big = Piece(text=item) if isinstance(item, str) else item
            small = _split(big.text, self._small)
            context = big.context or (big.text if len(small) > 1 else None)
            for text in small:
                yield big.model_copy(update={"text": text, "context": context})


class SemanticChunker:
    """Splits long text where its topic changes, found by comparing sentence embeddings.

    For long text without headings, such as transcripts. Sections within ``target_chars``
    stay whole and cost nothing. The others are embedded one extra time, each sentence
    together with the next, so indexing them takes about three times the embedding tokens.

    Args:
        embedder: Compares the sentences. It can be a cheaper one than the pipeline's.
        config: Chunk sizes. ``overlap_chars`` is used only for a sentence that is too long.
        sensitivity: The share of sentence boundaries, from 0 to 1, that count as a change
            of topic. Higher gives smaller chunks.
    """

    def __init__(
        self, embedder: Embedder, config: ChunkConfig | None = None, *, sensitivity: float = 0.1
    ) -> None:
        if not 0 <= sensitivity <= 1:
            raise ValueError(f"sensitivity must be in [0, 1], got {sensitivity}")
        self._embedder = embedder
        self._config = config or ChunkConfig()
        self._sensitivity = sensitivity

    def __repr__(self) -> str:
        return (
            f"SemanticChunker({self._embedder!r}, {self._config!r}, "
            f"sensitivity={self._sensitivity})"
        )

    def chunk(self, document: IngestedDocument) -> Iterable[Piece]:
        """Split ``document`` where its topic changes."""
        for page, heading_path, section in _sections(document):
            for text in self._by_topic(section):
                yield Piece(text=text, heading_path=heading_path, pages=(page,))

    def _by_topic(self, text: str) -> list[str]:
        config = self._config
        if config.size_fn(text) <= config.target_chars:
            return [text]
        units = self._units(text)
        gaps = self._gaps(text, units)
        smallest = config.target_chars // 4

        def size(first: int, last: int) -> int:
            return config.size_fn(text[units[first][0] : units[last - 1][1]].strip())

        def divide(first: int, last: int) -> list[tuple[int, int]]:
            """Cut a run of units that is too large at its clearest change of topic."""
            if last - first < 2 or size(first, last) <= config.max_chars:
                return [(first, last)]
            cuts = sorted(range(first + 1, last), key=lambda c: -gaps[c - 1])
            cut = next((c for c in cuts if min(size(first, c), size(c, last)) >= smallest), cuts[0])
            return [*divide(first, cut), *divide(cut, last)]

        ranked = sorted(range(1, len(units)), key=lambda c: -gaps[c - 1])
        cuts = [0, len(units)]
        for cut in ranked[: round(len(ranked) * self._sensitivity)]:  # clearest first
            at = bisect(cuts, cut)
            if min(size(cuts[at - 1], cut), size(cut, cuts[at])) >= smallest:
                cuts.insert(at, cut)
        return [
            piece
            for run in pairwise(cuts)
            for first, last in divide(*run)
            for piece in _split(text[units[first][0] : units[last - 1][1]], config)
        ]

    def _units(self, text: str) -> list[Span]:
        """Return the sentences. Code and tables count as one, unless they are too large."""
        half = self._config.target_chars // 2

        def short(part: str) -> bool:
            return self._config.size_fn(part) <= half

        units: list[Span] = []
        position = 0
        for start, end in [*((b.start, b.end) for b in find_blocks(text)), (len(text),) * 2]:
            for span in break_up(text, (position, start), (PARAGRAPH, SENTENCE), lambda _: False):
                units += break_up(text, span, (LINE, CLAUSE, WORD), short)
            units += break_up(text, (start, end), (LINE,), short)
            position = end
        return [span for span in units if trim(text[slice(*span)])]

    def _gaps(self, text: str, units: Sequence[Span]) -> list[float]:
        """Return how different the text before each cut is from the text after it, 0 to 2.

        Two units on each side are compared: one sentence alone says too little.
        """
        texts = [text[a[0] : b[1]].strip() for a, b in pairwise([units[0], *units, units[-1]])]
        vectors: list[tuple[float, ...]] = []
        for i in range(0, len(texts), _EMBED_BATCH):
            vectors += self._embedder.embed_documents(texts[i : i + _EMBED_BATCH]).vectors
        if len(vectors) != len(texts):
            raise EmbeddingBackendError(
                "Embedder returned a different number of vectors than texts",
                context={"n_texts": len(texts), "n_vectors": len(vectors)},
            )
        # texts[i] ends with unit i, and texts[i + 2] starts with unit i + 1.
        return [1 - _cosine(a, b) for a, b in zip(vectors, vectors[2:], strict=False)]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norms = math.hypot(*a) * math.hypot(*b)
    return sum(map(mul, a, b)) / norms if norms else 0.0


__all__ = [
    "FixedSizeChunker",
    "PageChunker",
    "RecordChunker",
    "SectionChunker",
    "SemanticChunker",
    "SmallToBigChunker",
]
