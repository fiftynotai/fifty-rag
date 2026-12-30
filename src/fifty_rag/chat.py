"""Chat models that write answers. Any object with a matching ``complete`` method fits."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import httpx

from fifty_rag._http import post_json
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


class OpenAICompatibleChat:
    """A :class:`ChatModel` over any OpenAI-style ``/chat/completions`` endpoint.

    The API key is sent only as a request header and never appears in ``repr``, logs or errors.

    Args:
        api_key: Raw API key.
        base_url: Endpoint base, e.g. ``"https://api.openai.com/v1"``.
        model: The chat model id.
        timeout: Seconds allowed per request.
        max_retries: Extra tries when the server is busy or cannot be reached.
        options: Extra request fields, e.g. ``{"temperature": 0}``.
        http_client: Your own ``httpx.Client``, if you need one.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = 2,
        options: dict[str, Any] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_retries = max_retries
        self._options = dict(options or {})
        self._client = http_client or httpx.Client(timeout=timeout)

    def __repr__(self) -> str:
        return f"OpenAICompatibleChat(model={self._model!r}, base_url={self._base_url!r})"

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply to ``user``."""
        return self.send(
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
        )[0]

    def send(self, messages: list[dict[str, Any]]) -> tuple[str, str | None]:
        """Send messages in the API's own format. Return the reply and why it ended.

        Raises:
            ChatError: If the model cannot be reached or gives no text.
        """
        context: dict[str, Any] = {"model": self._model}
        try:
            response = post_json(
                self._client,
                f"{self._base_url}/chat/completions",
                body={
                    "model": self._model,
                    "messages": messages,
                    **self._options,
                },
                headers={"Authorization": f"Bearer {self._api_key}"},
                max_retries=self._max_retries,
            )
        except httpx.HTTPError as exc:
            wrapped = type(exc).__name__
            raise ChatError(
                f"cannot reach the chat model: {wrapped}", context={**context, "wrapped": wrapped}
            ) from exc
        if response.status_code >= 400:
            raise ChatError(
                f"the chat model returned HTTP {response.status_code}",
                context={**context, "status_code": response.status_code},
            )
        try:
            choice = response.json()["choices"][0]
            content, reason = choice["message"].get("content"), choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ChatError("the chat model's response is malformed", context=context) from exc
        if not isinstance(content, str) or not content.strip():
            raise ChatError("the chat model returned no text", context=context)
        return content.strip(), reason


__all__ = ["ChatModel", "OpenAICompatibleChat"]
