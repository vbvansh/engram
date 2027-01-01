"""Search in the original messages (``retrieval.message_search``).

Stored memories are rewritten summaries and facts, so a small detail of a
message can be missing from them, and a message the gate skipped has no memory
at all. The event ledger in PostgreSQL still holds every message as it was
sent. This module finds the ones closest in meaning to a question.

The vectors are computed when a tenant is first asked about and then kept in
this process. Every question reads all messages of its tenant; a tenant with
very many messages would need stored, indexed vectors instead.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from engram import tokens as tok_mod

_MAX_VECTORS = 50_000  # about 75 MB


class _VectorCache:
    """Message vectors by (tenant, event); the least recently used go first."""

    def __init__(self, size: int = _MAX_VECTORS) -> None:
        self._size = size
        self._vectors: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, embed: Any, tenant_id: str, messages: Sequence[tuple[str, str]]) -> np.ndarray:
        """One vector per (event id, text), computing only the missing ones."""

        with self._lock:  # parallel questions must not embed the same messages twice
            found: dict[str, np.ndarray] = {}
            for event_id, _text in messages:
                vector = self._vectors.get((tenant_id, event_id))
                if vector is not None:
                    found[event_id] = vector
                    self._vectors.move_to_end((tenant_id, event_id))
            missing = [item for item in messages if item[0] not in found]
            if missing:
                vectors = embed.embed_batch([text for _event_id, text in missing])
                for (event_id, _text), vector in zip(missing, vectors, strict=True):
                    found[event_id] = np.asarray(vector, dtype=np.float32)
                    self._vectors[(tenant_id, event_id)] = found[event_id]
                while len(self._vectors) > self._size:
                    self._vectors.popitem(last=False)
            return np.stack([found[event_id] for event_id, _text in messages])


_cache = _VectorCache()


def find_messages(
    repository: Any, embed: Any, query: str, *, tenant_id: str, budget: int
) -> list[str]:
    """The original messages closest to ``query`` that fit into ``budget`` tokens."""

    texts: dict[str, str] = {}
    for event in repository.list_messages(tenant_id=tenant_id):
        text = _message_text(event["payload"])
        if text:
            texts[str(event["event_id"])] = text
    if not texts or budget <= 0:
        return []
    messages = list(texts.items())
    scores = _cache.get(embed, tenant_id, messages) @ np.asarray(
        embed.embed(query), dtype=np.float32
    )
    picked: list[str] = []
    for position in np.argsort(-scores, kind="stable"):
        text = messages[position][1]
        size = tok_mod.count_tokens(text)
        if size > budget:
            if not picked:  # one very long message: its beginning is better than nothing
                picked.append(tok_mod.truncate_to_tokens(text, budget, from_end=False))
            break
        picked.append(text)
        budget -= size
    return picked


def _message_text(payload: Mapping[str, Any]) -> str:
    """Both turns of a stored message, each with the time it was said."""

    pair = payload.get("turn_pair") or payload.get("turn_group") or payload
    lines = []
    for role in ("user", "assistant"):
        turn = pair.get(role) if isinstance(pair, Mapping) else None
        said_at = turn.get("timestamp") if isinstance(turn, Mapping) else None
        content = str((turn.get("content") if isinstance(turn, Mapping) else turn) or "").strip()
        if not content:
            continue
        if said_at and str(said_at) not in content:
            content = f"[{said_at}] {content}"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


__all__ = ["find_messages"]
