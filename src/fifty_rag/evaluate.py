"""Score a search setup against questions with known answers.

Write 20 or more real questions, say which documents answer each, and compare settings::

    cases = load_eval_cases("questions.json")
    for mode in ("vector", "keyword", "hybrid"):
        print(mode, evaluate(rag, cases, mode=mode))
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from fifty_rag.errors import EvaluationError
from fifty_rag.pipeline import RagPipeline
from fifty_rag.store.filters import Where


class EvalCase(BaseModel):
    """A question and the documents that answer it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(min_length=1)
    doc_ids: tuple[str, ...] = Field(min_length=1, description="Ids of the right documents.")
    where: Where | None = Field(default=None, description="Filter to search this one with.")


class EvalOutcome(BaseModel):
    """What the search did for one question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case: EvalCase
    found: tuple[str, ...] = Field(description="Documents found, best first, without repeats.")
    rank: int | None = Field(description="Place of the first right document, from 1.")

    @property
    def recall(self) -> float:
        """Share of the right documents that were found."""
        wanted = set(self.case.doc_ids)
        return len(wanted & set(self.found)) / len(wanted)


class EvalReport(BaseModel):
    """Scores from 0 to 1 over all questions. Higher is better."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    k: int = Field(description="Chunks fetched per question.")
    outcomes: tuple[EvalOutcome, ...] = Field(min_length=1)

    @property
    def hit_rate(self) -> float:
        """Share of questions with at least one right document found."""
        return sum(o.rank is not None for o in self.outcomes) / len(self.outcomes)

    @property
    def recall(self) -> float:
        """Average share of the right documents that were found."""
        return sum(o.recall for o in self.outcomes) / len(self.outcomes)

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank: 1 if the right document always comes first, 0.5 if second."""
        return sum(1 / o.rank for o in self.outcomes if o.rank) / len(self.outcomes)

    @property
    def misses(self) -> tuple[EvalOutcome, ...]:
        """The questions for which no right document was found."""
        return tuple(o for o in self.outcomes if o.rank is None)

    def __str__(self) -> str:
        return (
            f"hit rate {self.hit_rate:.2f}, recall {self.recall:.2f}, MRR {self.mrr:.2f} "
            f"({len(self.outcomes)} questions, k={self.k})"
        )


def evaluate(
    rag: RagPipeline, cases: Sequence[EvalCase], *, k: int = 5, **options: Any
) -> EvalReport:
    """Search for every question and score what comes back.

    Args:
        rag: An indexed pipeline.
        cases: The questions.
        k: Chunks to fetch per question.
        options: Passed to :meth:`RagPipeline.search`, e.g. ``mode="keyword"``.

    Raises:
        ValueError: If there are no cases.
    """
    if not cases:
        raise ValueError("no cases to evaluate")
    outcomes = []
    for case in cases:
        filters = {} if case.where is None else {"where": case.where}
        hits = rag.search(case.question, k=k, **{**options, **filters}).chunks
        found = tuple(dict.fromkeys(hit.citation.doc_id for hit in hits))
        rank = next((i for i, doc_id in enumerate(found, 1) if doc_id in case.doc_ids), None)
        outcomes.append(EvalOutcome(case=case, found=found, rank=rank))
    return EvalReport(k=k, outcomes=tuple(outcomes))


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Read cases from a JSON list of ``{"question": "...", "doc_ids": ["..."]}``.

    Raises:
        EvaluationError: If the file is unreadable or not in that form.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return TypeAdapter(list[EvalCase]).validate_python(data)
    except (OSError, ValueError, ValidationError) as exc:
        raise EvaluationError(f"cannot read eval cases from {str(path)!r}: {exc}") from exc


__all__ = ["EvalCase", "EvalOutcome", "EvalReport", "evaluate", "load_eval_cases"]
