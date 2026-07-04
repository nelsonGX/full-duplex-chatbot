"""In-process asyncio pub/sub. Swap the guts for NATS later; keep this interface."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import AsyncIterator


class EventBus:
    def __init__(self, maxsize: int = 256) -> None:
        self._subs: dict[str, list[asyncio.Queue]] = defaultdict(list)
        self._maxsize = maxsize

    async def publish(self, topic: str, event: object) -> None:
        for q in list(self._subs.get(topic, ())):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # ponytail: drop-oldest on a full subscriber queue — a slow consumer
                # must never stall producers on the hot path. Bump maxsize if it bites.
                _ = q.get_nowait()
                q.put_nowait(event)

    async def subscribe(self, topic: str) -> AsyncIterator[object]:
        q: asyncio.Queue = asyncio.Queue(self._maxsize)
        self._subs[topic].append(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._subs[topic].remove(q)
