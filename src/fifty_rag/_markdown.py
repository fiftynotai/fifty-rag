"""Markdown helpers shared by loading and chunking."""

from __future__ import annotations

import re
from collections.abc import Iterable

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")


def fenced_lines(lines: Iterable[str]) -> list[bool]:
    """Say for each line whether it belongs to a fenced code block, its fences included."""
    result = []
    fence: str | None = None
    for line in lines:
        match = _FENCE_RE.match(line)
        inside = fence is not None
        if match:
            marks, info = match.groups()
            if fence is None:
                if "`" not in info:  # ```code``` on one line is not a fence
                    fence = marks
                    inside = True
            elif marks[0] == fence[0] and len(marks) >= len(fence) and not info.strip():
                fence = None
        result.append(inside)
    return result
