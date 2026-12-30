"""``ApiReranker``: a rerank model of any provider with a ``/rerank`` endpoint."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from fifty_rag._http import ApiClient
from fifty_rag.errors import RerankError


class ApiReranker:
    """A :class:`~fifty_rag.RerankClient` over the ``/rerank`` format most providers share.

    Cohere, Jina, Voyage, OpenRouter and vLLM have it. For a provider with chat models only,
    use :class:`~fifty_rag.ChatReranker`. The key never appears in ``repr``, logs or errors.

    Args:
        base_url: The provider's address, up to and without ``/rerank``.
        api_key: Your key there. A local server that needs none takes any text.
        model: The rerank model's id at that provider.
        timeout: Seconds allowed per request.
        max_retries: Extra tries when the server is busy or cannot be reached.
        options: Extra request fields.
        http_client: Your own ``httpx.Client``, if you need one.

    Raises:
        ValueError: If ``base_url``, ``api_key`` or ``model`` is missing.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        max_retries: int = 1,
        options: dict[str, Any] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api = ApiClient(
            "ApiReranker",
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
            max_retries=max_retries,
            options=options,
            http_client=http_client,
        )

    def __repr__(self) -> str:
        return f"ApiReranker({self._api!r})"

    def rerank(self, query: str, passages: Sequence[str], *, top_n: int) -> tuple[int, ...]:
        """Return the positions of the ``top_n`` best passages, best first."""
        if not passages:
            return ()
        # Providers name the limit differently (top_n, top_k), so all are ranked and cut here.
        body = {"query": query, "documents": list(passages)}
        reply = self._api.post("/rerank", body, error=RerankError)
        try:
            items = reply["results"] if "results" in reply else reply["data"]
            scores = {int(item["index"]): float(item["relevance_score"]) for item in items}
        except (KeyError, TypeError, ValueError) as exc:
            raise RerankError(
                f"the reply of {self._api.model!r} is malformed", context={"model": self._api.model}
            ) from exc
        order = sorted((i for i in scores if 0 <= i < len(passages)), key=lambda i: -scores[i])
        if not order:
            raise RerankError(
                f"{self._api.model!r} ranked no passages", context={"model": self._api.model}
            )
        return tuple(order[:top_n])


__all__ = ["ApiReranker"]
