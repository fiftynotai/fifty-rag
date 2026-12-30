"""``ChatReranker``: has a chat model put passages in order.

The answer may be wrapped in prose or code fences: the first JSON array is read, and invalid
or repeated numbers are dropped.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Final

from fifty_rag.chat import ChatModel
from fifty_rag.errors import ChatError, RerankError
from fifty_rag.rerank.prompt import DEFAULT_RERANK_SYSTEM_PROMPT, build_user_message

_ARRAY_RE: Final = re.compile(r"\[.*?\]", re.DOTALL)


class ChatReranker:
    """A :class:`~fifty_rag.RerankClient` that asks a chat model.

    For providers without rerank models. :class:`~fifty_rag.ApiReranker` is faster and cheaper.

    Args:
        chat: Any chat model, e.g. an :class:`~fifty_rag.ApiChat`. It can be another one than
            the pipeline's.
        system_prompt: Replaces the instructions. The reply must stay a JSON array.
    """

    def __init__(
        self, chat: ChatModel, *, system_prompt: str = DEFAULT_RERANK_SYSTEM_PROMPT
    ) -> None:
        self._chat = chat
        self._system_prompt = system_prompt

    def __repr__(self) -> str:
        return f"ChatReranker({self._chat!r})"

    def rerank(self, query: str, passages: Sequence[str], *, top_n: int) -> tuple[int, ...]:
        """Return the positions of the ``top_n`` best passages, best first."""
        if not passages:
            return ()
        try:
            reply = self._chat.complete(self._system_prompt, build_user_message(query, passages))
        except ChatError as exc:
            raise RerankError(f"cannot rerank: {exc}", context=exc.context) from exc
        found = _ARRAY_RE.search(reply)
        try:
            entries = json.loads(found[0]) if found else []
        except ValueError:
            entries = []
        numbers = [
            int(e)
            for e in entries
            if (isinstance(e, int) and not isinstance(e, bool))
            or (isinstance(e, str) and e.strip().isdecimal())
        ]
        order = [i for i in dict.fromkeys(numbers) if 0 <= i < len(passages)]
        if not order:
            raise RerankError(
                "the chat model's reply has no passage numbers", context={"n": len(passages)}
            )
        return tuple(order[:top_n])


__all__ = ["ChatReranker"]
