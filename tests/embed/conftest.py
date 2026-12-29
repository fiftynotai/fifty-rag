"""Helpers for the embedding tests: mock HTTP clients and response bodies."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

# A constant fake secret used across the no-leak assertions; deliberately
# distinctive so a substring search for it in repr/logs/context is unambiguous.
FAKE_API_KEY = "sk-test-SECRET-do-not-leak-0123456789"


def make_mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """Build an :class:`httpx.Client` wired to a ``MockTransport`` over ``handler``.

    The returned client makes no network calls — every request is answered by
    ``handler``. This is the in-box (zero new dependency) seam for the backend
    shape tests.
    """
    return httpx.Client(transport=httpx.MockTransport(handler))


def gemini_batch_response(dim: int, n: int) -> dict[str, Any]:
    """Build a well-formed ``batchEmbedContents`` response body for ``n`` inputs."""
    return {"embeddings": [{"values": [float(j) / 10.0 for j in range(dim)]} for _ in range(n)]}


def gemini_single_response(dim: int) -> dict[str, Any]:
    """Build a well-formed ``embedContent`` (single) response body."""
    return {"embedding": {"values": [float(j) / 10.0 for j in range(dim)]}}


def openai_response(dim: int, n: int, *, with_index: bool = True) -> dict[str, Any]:
    """Build a well-formed OpenAI ``/embeddings`` response body for ``n`` inputs."""
    data: list[dict[str, Any]] = []
    for i in range(n):
        entry: dict[str, Any] = {"embedding": [float(j) / 10.0 for j in range(dim)]}
        if with_index:
            entry["index"] = i
        data.append(entry)
    return {"object": "list", "data": data, "model": "test-model"}
