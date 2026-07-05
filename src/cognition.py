"""Speculative generation (spec §3). Claude streaming + prompt caching.

While the user speaks, on each *materially* new partial we (re)start a streaming
generation treating the partial as the provisional turn — max 1 concurrent. Tokens
are buffered, NOT spoken. On turn end the floor controller asks us to finalize:
if the final transcript ≈ the speculated one we release the buffer (HIT); else we
regenerate from the final (MISS — cheap thanks to the cached prefix).
"""
from __future__ import annotations

import asyncio
import unicodedata
import time
from typing import AsyncIterator

from .config import settings
from .context import Context
from .logging_setup import get_logger
from .metrics import metrics

log = get_logger("cognition")

# short, common fillers/stopwords — changes limited to these are NOT material
_STOP = {
    "um", "uh", "er", "ah", "like", "you", "know", "i", "a", "the", "so", "well",
    "just", "mean", "kind", "of", "sort", "and", "but", "to", "is", "it", "that",
}


def _is_cjk(ch: str) -> bool:
    name = unicodedata.name(ch, "")
    return (
        "CJK UNIFIED IDEOGRAPH" in name
        or "HIRAGANA" in name
        or "KATAKANA" in name
        or "HANGUL" in name
    )


def content_tokens(text: str) -> list[str]:
    """Language-agnostic content units for partial materiality.

    English-like text can use whitespace tokens after stopword removal. CJK ASR
    partials often arrive without spaces, so each CJK character is a content
    unit; otherwise a whole Chinese sentence looks like one token and never
    crosses the default +2 materiality threshold.
    """
    tokens: list[str] = []
    word: list[str] = []
    for ch in text.lower():
        if _is_cjk(ch):
            if word:
                w = "".join(word)
                if w not in _STOP:
                    tokens.append(w)
                word.clear()
            tokens.append(ch)
        elif ch.isalnum():
            word.append(ch)
        else:
            if word:
                w = "".join(word)
                if w not in _STOP:
                    tokens.append(w)
                word.clear()
    if word:
        w = "".join(word)
        if w not in _STOP:
            tokens.append(w)
    return tokens


def is_material(prev: str, curr: str, min_delta: int = None) -> bool:
    """True if `curr` adds >= min_delta content tokens vs `prev` (spec §3.2)."""
    min_delta = settings.materiality_min_content_delta if min_delta is None else min_delta
    pc, cc = set(content_tokens(prev)), set(content_tokens(curr))
    return len(cc - pc) >= min_delta or len(cc) < len(pc)  # also material if user restarted


def similarity(a: str, b: str) -> float:
    try:
        from rapidfuzz.fuzz import token_set_ratio
        return token_set_ratio(a, b) / 100.0
    except Exception:
        # ponytail: stdlib fallback if rapidfuzz missing
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()


class ClauseAggregator:
    """Token stream -> clause strings at punctuation or length boundary."""
    _ENDINGS = ".?!,;:—\n。？！，；"

    def __init__(self, min_chars: int = 12) -> None:
        self._buf = ""
        self.min_chars = min_chars

    def feed(self, token: str) -> list[str]:
        self._buf += token
        out = []
        while True:
            cut = -1
            for i, ch in enumerate(self._buf):
                if ch in self._ENDINGS and i + 1 >= self.min_chars:
                    cut = i + 1
                    break
            if cut == -1:
                break
            out.append(self._buf[:cut].strip())
            self._buf = self._buf[cut:]
        return [c for c in out if c]

    def flush(self) -> str:
        c, self._buf = self._buf.strip(), ""
        return c

    def flush_partial(self, min_chars: int) -> str:
        if len(self._buf.strip()) < min_chars:
            return ""
        c, self._buf = self._buf.strip(), ""
        return c


class _AnthropicStream:
    """Wraps one streaming Claude call, pushing text deltas into a queue."""

    def __init__(self, ctx: Context, partial: str) -> None:
        self.ctx = ctx
        self.partial = partial
        self.tokens: list[str] = []
        self.done = asyncio.Event()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            from anthropic import AsyncAnthropic
        except Exception as e:
            log.warning("anthropic_unavailable", err=str(e))
            self.tokens.append("(offline: cognition model unavailable)")
            self.done.set()
            return
        if not settings.anthropic_api_key and not settings.deepseek_api_key:
            self.tokens.append("I can't reach my language model right now.")
            self.done.set()
            return
        client = AsyncAnthropic(api_key=settings.deepseek_api_key, base_url="https://api.deepseek.com/anthropic") if settings.use_deepseek else AsyncAnthropic(api_key=settings.anthropic_api_key)
        try:
            async with client.messages.stream(
                model=settings.cognition_model,
                max_tokens=256,
                system=self.ctx.system_blocks(),
                messages=self.ctx.message_blocks(self.partial),
            ) as stream:
                async for text in stream.text_stream:
                    self.tokens.append(text)
                final = await stream.get_final_message()
                metrics.add_usage(settings.cognition_model, final.usage)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("cognition_stream_error", err=str(e))
        finally:
            self.done.set()

    async def cancel(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass


class Speculator:
    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self._stream: _AnthropicStream | None = None
        self._spec_partial = ""
        self._last_material = ""
        self._last_ts = 0.0

    async def on_partial(self, text: str) -> None:
        """Called on every ASR partial. Debounce + materiality, then (re)speculate."""
        now = time.perf_counter()
        if (now - self._last_ts) * 1000 < settings.materiality_debounce_ms:
            return
        if not is_material(self._last_material, text):
            return
        self._last_ts = now
        self._last_material = text
        await self._restart(text)

    async def _restart(self, partial: str) -> None:
        if self._stream:
            await self._stream.cancel()
        log.info("speculate", partial=partial[:80])
        self._spec_partial = partial
        self._stream = _AnthropicStream(self.ctx, partial)
        self._stream.start()

    async def finalize(self, final_text: str) -> AsyncIterator[str]:
        """Release buffer on a hit, else regenerate. Yields clause strings."""
        agg = ClauseAggregator()
        first_clause_sent = False
        first_deadline = time.perf_counter() + settings.first_clause_soft_flush_ms / 1000
        sim = similarity(self._spec_partial, final_text) if self._stream else 0.0
        hit = self._stream is not None and sim >= settings.speculation_similarity_threshold

        if hit:
            metrics.spec_hit()
            log.info("speculation_hit", sim=round(sim, 3), final=final_text[:80])
            stream = self._stream
        else:
            if self._stream:
                discarded = sum(len(t) for t in self._stream.tokens)
                await self._stream.cancel()
                metrics.spec_miss(discarded)
                log.info("speculation_miss", sim=round(sim, 3), final=final_text[:80])
            self.ctx.add_user(final_text)  # regen from the real turn
            stream = _AnthropicStream(self.ctx, None)
            stream.start()

        if hit:
            self.ctx.add_user(final_text)

        # drain the stream (already-buffered tokens flush immediately), chunk to clauses.
        # The floor controller accumulates what's actually spoken and writes the
        # assistant turn (with a truncation marker if barge-in cut us off).
        i = 0
        while True:
            while i < len(stream.tokens):
                for clause in agg.feed(stream.tokens[i]):
                    first_clause_sent = True
                    yield clause
                i += 1
                if not first_clause_sent and time.perf_counter() >= first_deadline:
                    first = agg.flush_partial(settings.first_clause_min_chars)
                    if first:
                        first_clause_sent = True
                        yield first
            if not first_clause_sent and time.perf_counter() >= first_deadline:
                first = agg.flush_partial(settings.first_clause_min_chars)
                if first:
                    first_clause_sent = True
                    yield first
            if stream.done.is_set() and i >= len(stream.tokens):
                break
            await asyncio.sleep(0.01)
        tail = agg.flush()
        if tail:
            yield tail
        self._stream = None
        self._spec_partial = ""
