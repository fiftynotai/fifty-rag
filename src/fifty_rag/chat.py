"""Chat models that write answers. Any object with a matching ``complete`` method fits."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import httpx

from fifty_rag._http import ApiClient
from fifty_rag.errors import ChatError


@runtime_checkable
class ChatModel(Protocol):
    """Writes a reply to one message."""

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply.

        Raises:
            ChatError: If the model cannot be reached or gives no text.
        """
        ...


class ApiChat:
    """A :class:`ChatModel` over any provider's OpenAI-style ``/chat/completions`` endpoint.

    The key never appears in ``repr``, logs or errors.

    Args:
        base_url: The provider's address, up to and without ``/chat/completions``.
        api_key: Your key there. A local server that needs none takes any text.
        model: The chat model's id at that provider.
        timeout: Seconds allowed per request.
        max_retries: Extra tries when the server is busy or cannot be reached.
        options: Extra request fields, e.g. ``{"temperature": 0}``.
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
        timeout: float = 120.0,
        max_retries: int = 2,
        options: dict[str, Any] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api = ApiClient(
            "ApiChat",
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
            max_retries=max_retries,
            options=options,
            http_client=http_client,
        )

    def __repr__(self) -> str:
        return f"ApiChat({self._api!r})"

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply to ``user``."""
        return read_reply(
            self._api, [{"role": "system", "content": system}, {"role": "user", "content": user}]
        )[0]


def read_reply(api: ApiClient, messages: list[dict[str, Any]]) -> tuple[str, str | None]:
    """Send messages in the API's own format. Return the reply and why it ended.

    Raises:
        ChatError: If the model cannot be reached or gives no text.
    """
    reply = api.post("/chat/completions", {"messages": messages}, error=ChatError)
    context = {"model": api.model}
    try:
        choice = reply["choices"][0]
        content, reason = choice["message"].get("content"), choice.get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ChatError(f"the reply of {api.model!r} is malformed", context=context) from exc
    if not isinstance(content, str) or not content.strip():
        raise ChatError(f"{api.model!r} returned no text", context=context)
    return content.strip(), reason


__all__ = ["ApiChat", "ChatModel"]
