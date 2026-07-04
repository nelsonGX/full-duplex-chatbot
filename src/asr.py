"""Streaming ASR. ASRProvider ABC + AssemblyAI Universal-Streaming impl.

AssemblyAI v3 streaming: binary PCM16 in, JSON turns out with word-level
partials. Auto-reconnects with backoff; a dropped socket never kills the loop.
ScriptedASR drives transcripts from a text script for tests (no key/mic needed).
"""
from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod

from .bus import EventBus
from .config import settings
from .events import T, TranscriptFinal, TranscriptPartial
from .logging_setup import get_logger

log = get_logger("asr")

AAI_URL = "wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&format_turns=false"


def _to_hant(text: str) -> str:
    # AssemblyAI emits Simplified; we only care about zh/en. No-op on English.
    from zhconv import convert
    return convert(text, "zh-hant")


class ASRProvider(ABC):
    @abstractmethod
    async def run(self) -> None: ...


class AssemblyAIASR(ASRProvider):
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus

    async def run(self) -> None:
        if not settings.assemblyai_api_key:
            log.warning("aai_no_key", note="ASR disabled; set ASSEMBLYAI_API_KEY or use ScriptedASR")
            return
        import websockets

        backoff = 1.0
        while True:
            try:
                async with websockets.connect(
                    AAI_URL, additional_headers={"Authorization": settings.assemblyai_api_key}
                ) as ws:
                    log.info("aai_connected")
                    backoff = 1.0
                    await asyncio.gather(self._send(ws), self._recv(ws))
            except Exception as e:
                log.warning("aai_reconnect", err=str(e), backoff=backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def _send(self, ws) -> None:
        # AssemblyAI requires 50-1000 ms audio payloads (close code 3007 otherwise).
        # Mic frames are 20 ms, so batch ~5 into one ~100 ms chunk before sending.
        need = int(settings.input_sample_rate * 2 * 0.1)  # bytes for 100 ms of s16le
        buf = bytearray()
        async for frame in self.bus.subscribe(T.MIC_FRAME):
            buf.extend(frame.pcm)
            if len(buf) >= need:
                await ws.send(bytes(buf))
                buf.clear()

    async def _recv(self, ws) -> None:
        last_partial = ""
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") != "Turn":
                continue
            text = _to_hant(msg.get("transcript", "").strip())
            if not text:
                continue
            words = msg.get("words") or []
            if msg.get("end_of_turn"):
                await self.bus.publish(T.ASR_FINAL, TranscriptFinal(text, words=words))
                last_partial = ""
            elif text != last_partial:
                last_partial = text
                await self.bus.publish(T.ASR_PARTIAL, TranscriptPartial(text, words=words))


class ScriptedASR(ASRProvider):
    """Emits scripted utterances as word-level partials, gated by VAD events.

    `script` is a list of utterance strings; the Nth speech_start plays the Nth
    utterance, emitting a partial per word, then a final on speech_end.
    """

    def __init__(self, bus: EventBus, script: list[str], word_ms: int = 120) -> None:
        self.bus = bus
        self.script = script
        self.word_ms = word_ms
        self._idx = 0

    async def run(self) -> None:
        from .events import VadEvent
        task: asyncio.Task | None = None
        async for ev in self.bus.subscribe(T.VAD):
            assert isinstance(ev, VadEvent)
            if ev.kind == "speech_start" and self._idx < len(self.script):
                utt = self.script[self._idx]
                task = asyncio.create_task(self._emit_words(utt))
            elif ev.kind == "speech_end" and self._idx < len(self.script):
                if task:
                    task.cancel()
                await self.bus.publish(T.ASR_FINAL, TranscriptFinal(self.script[self._idx]))
                self._idx += 1

    async def _emit_words(self, utt: str) -> None:
        words = utt.split()
        acc = []
        for w in words:
            acc.append(w)
            await self.bus.publish(T.ASR_PARTIAL, TranscriptPartial(" ".join(acc)))
            await asyncio.sleep(self.word_ms / 1000)
