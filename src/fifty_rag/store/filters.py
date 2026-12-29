"""Metadata filters, shared by every store.

A filter is a mapping whose entries must all match:

* ``{"team": "support"}``: equal to the value.
* ``{"team": ["support", "sales"]}``: equal to one of the values.
* ``{"year": {"$gte": 2024, "$lt": 2026}}``: a number in range (``$gt``, ``$gte``,
  ``$lt``, ``$lte``).

A record without the key never matches. Text, numbers and booleans are kept apart: ``1``
does not equal ``"1"`` or ``True``.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

from fifty_rag.ingest.models import UNSAFE_KEY_RE, Scalar

Where = Mapping[str, Scalar | Sequence[Scalar] | Mapping[str, int | float]]

RANGE_OPS: Final[dict[str, Callable[[Any, Any], bool]]] = {
    "$gt": operator.gt,
    "$gte": operator.ge,
    "$lt": operator.lt,
    "$lte": operator.le,
}

Condition = tuple[str, str, Any]
"""``(key, op, value)`` where op is ``$eq``, ``$in`` or a range operator."""


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def parse_where(where: Where | None) -> list[Condition]:
    """Validate a filter and flatten it to conditions.

    An invalid filter raises instead of matching everything, so a mistake in a filter
    that separates customers cannot expose another customer's documents.

    Raises:
        ValueError: If a key, operator or value is not supported.
    """
    conditions: list[Condition] = []
    for key, value in (where or {}).items():
        if not isinstance(key, str) or not key or key.startswith("$"):
            raise ValueError(f"invalid filter key: {key!r}")
        if UNSAFE_KEY_RE.search(key):
            raise ValueError(f"filter key {key!r} has a character no metadata key can have")
        if isinstance(value, str | int | float):
            conditions.append((key, "$eq", value))
        elif isinstance(value, Mapping):
            if not value:
                raise ValueError(f"filter on {key!r} is empty")
            for op, bound in value.items():
                if op not in RANGE_OPS:
                    raise ValueError(f"unknown filter operator {op!r} on {key!r}")
                if not _is_number(bound):
                    raise ValueError(f"filter {op} on {key!r} needs a number")
                conditions.append((key, op, bound))
        elif isinstance(value, list | tuple | set | frozenset):
            options = list(value)
            if not options or not all(isinstance(v, str | int | float) for v in options):
                raise ValueError(f"filter on {key!r} needs a non-empty list of plain values")
            if all(_is_number(v) for v in options):
                if any(isinstance(v, float) for v in options):
                    options = [float(v) for v in options]
            elif len({type(v) for v in options}) > 1:
                raise ValueError(f"filter on {key!r} mixes text, numbers and booleans")
            conditions.append((key, "$in", options))
        else:
            raise ValueError(f"unsupported filter value on {key!r}: {type(value).__name__}")
    return conditions


def _same(a: object, b: object) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def matches(metadata: Mapping[str, Scalar], conditions: Sequence[Condition]) -> bool:
    """Return whether ``metadata`` satisfies every condition."""
    for key, op, wanted in conditions:
        if key not in metadata:
            return False
        value = metadata[key]
        if op == "$eq":
            ok = _same(value, wanted)
        elif op == "$in":
            ok = any(_same(value, option) for option in wanted)
        else:
            ok = _is_number(value) and RANGE_OPS[op](value, wanted)
        if not ok:
            return False
    return True


__all__ = ["RANGE_OPS", "Condition", "Where", "matches", "parse_where"]
