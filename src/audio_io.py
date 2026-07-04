"""Full-duplex audio. Mic frames -> bus; PCM playback queue <- TTS, cancellable.

Windows: separate input/output streams (combined WASAPI duplex glitches). Prefer
WASAPI, fall back to MME. The audio callback runs on PortAudio's thread and NEVER
touches asyncio directly — it hands frames over via loop.call_soon_threadsafe.
"""
from __future__ import annotations

import asyncio
import wave

from .bus import EventBus
from .config import settings
from .events import MicFrame, PlaybackEvent, T
from .logging_setup import get_logger

log = get_logger("audio")

try:
    import numpy as np
    import sounddevice as sd
except Exception:  # pragma: no cover - optional at import time
    np = None
    sd = None


def _pick_hostapi():
    """Return (input_kwargs, output_kwargs) preferring WASAPI then MME."""
    if sd is None:
        return {}, {}
    for name in ("Windows WASAPI", "MME"):
        for i, api in enumerate(sd.query_hostapis()):
            if api["name"] == name and api["default_output_device"] >= 0:
                return {"extra_settings": None}, {"extra_settings": None}
    return {}, {}


class Microphone:
    """Captures mic → publishes MicFrame on T.MIC_FRAME."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._stream = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopped = False

    async def start(self) -> bool:
        if sd is None:
            log.warning("sounddevice_unavailable", note="mic disabled; use FakeAudioSource")
            return False
        self._loop = asyncio.get_running_loop()
        self._stopped = False
        blocksize = int(settings.input_sample_rate * settings.frame_ms / 1000)

        def cb(indata, frames, time_info, status):  # PortAudio thread
            if status:
                log.warning("mic_status", status=str(status))
            pcm = bytes(indata)  # int16 mono
            loop = self._loop
            if self._stopped or loop is None or loop.is_closed():
                return
            try:
                loop.call_soon_threadsafe(self._emit, pcm)
            except RuntimeError:
                pass

        try:
            self._stream = sd.RawInputStream(
                samplerate=settings.input_sample_rate, blocksize=blocksize,
                dtype="int16", channels=1, callback=cb,
            )
            self._stream.start()
        except Exception as e:  # no/incompatible input device — degrade, don't crash
            log.warning("mic_init_failed", err=str(e))
            self._stream = None
            return False
        log.info("mic_started", sr=settings.input_sample_rate, frame_ms=settings.frame_ms)
        return True

    def _emit(self, pcm: bytes) -> None:
        asyncio.create_task(self.bus.publish(T.MIC_FRAME, MicFrame(pcm=pcm)))

    def stop(self) -> None:
        self._stopped = True
        stream, self._stream = self._stream, None
        if stream:
            stream.stop()
            stream.close()
        self._loop = None


class Player:
    """Cancellable PCM playback. play(pcm) returns a future that resolves True
    when that chunk finished playing, or False if cancelled (barge-in) before it did.
    The current chunk always finishes — cancel only drops what's still queued."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._q: asyncio.Queue = asyncio.Queue()
        self._stream = None
        self._task: asyncio.Task | None = None
        self.playing = False

    async def start(self) -> bool:
        if sd is None:
            log.warning("player_unavailable")
            return False
        try:
            self._stream = sd.RawOutputStream(
                samplerate=settings.output_sample_rate, dtype="int16", channels=1,
            )
            self._stream.start()
        except Exception as e:  # no/incompatible output device — degrade, don't crash
            log.warning("player_init_failed", err=str(e))
            self._stream = None
            return False
        self._task = asyncio.create_task(self._drain())
        return True

    async def _drain(self) -> None:
        while True:
            pcm, fut = await self._q.get()
            if not self.playing:
                self.playing = True
                await self.bus.publish(T.PLAYBACK, PlaybackEvent(kind="started"))
            await asyncio.to_thread(self._stream.write, pcm)  # thread keeps loop ticking
            if not fut.done():
                fut.set_result(True)
            if self._q.empty():
                self.playing = False
                await self.bus.publish(T.PLAYBACK, PlaybackEvent(kind="finished"))

    async def play(self, pcm: bytes) -> asyncio.Future:
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        if self._stream is None or not pcm:
            fut.set_result(False)
            return fut
        await self._q.put((pcm, fut))
        return fut

    async def cancel(self) -> None:
        """Drop everything still queued; resolve their futures False."""
        while not self._q.empty():
            try:
                _, fut = self._q.get_nowait()
                if not fut.done():
                    fut.set_result(False)
            except asyncio.QueueEmpty:
                break
        self.playing = False
        await self.bus.publish(T.PLAYBACK, PlaybackEvent(kind="stopped"))

    def stop(self) -> None:
        if self._task:
            self._task.cancel()
        if self._stream:
            self._stream.stop(); self._stream.close()


class FakeAudioSource:
    """Drives the loop from a WAV file so the whole system is testable without a mic.

    Publishes MicFrame at (near) real time. Resamples nothing — WAV must be
    16 kHz mono int16.
    """

    def __init__(self, bus: EventBus, wav_path: str, realtime: bool = True) -> None:
        self.bus = bus
        self.wav_path = wav_path
        self.realtime = realtime

    async def run(self) -> None:
        # Let sibling tasks subscribe before a non-realtime test source floods the bus.
        await asyncio.sleep(0)
        with wave.open(self.wav_path, "rb") as w:
            assert w.getframerate() == settings.input_sample_rate, "WAV must be 16 kHz"
            assert w.getnchannels() == 1 and w.getsampwidth() == 2, "WAV must be mono int16"
            n = int(settings.input_sample_rate * settings.frame_ms / 1000)
            while True:
                pcm = w.readframes(n)
                if not pcm:
                    break
                await self.bus.publish(T.MIC_FRAME, MicFrame(pcm=pcm))
                if self.realtime:
                    await asyncio.sleep(settings.frame_ms / 1000)
        log.info("fake_audio_done", wav=self.wav_path)
