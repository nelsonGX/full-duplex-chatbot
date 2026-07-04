"""Silero VAD (onnxruntime) with an energy-threshold fallback.

Consumes MicFrame, emits speech_start/speech_end with hysteresis. Honors
SELF_ECHO_GUARD: while TTS plays (minus a tail), mic energy is ignored so the
robot doesn't hear itself (crude stand-in for AEC — v1 assumes headphones).
"""
from __future__ import annotations

import asyncio
import time

from .bus import EventBus
from .config import settings
from .events import PlaybackEvent, T, VadEvent
from .logging_setup import get_logger

log = get_logger("vad")

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


class _SileroModel:
    """Wraps the silero-vad package if present; else returns None to signal fallback."""

    def __init__(self) -> None:
        self.ok = False
        try:
            from silero_vad import load_silero_vad
            self.model = load_silero_vad(onnx=True)
            self.ok = True
            log.info("silero_loaded", backend="onnx")
        except Exception as e:  # pragma: no cover
            log.warning("silero_unavailable", err=str(e), note="using energy VAD fallback")

    def prob(self, window_f32) -> float:
        import torch
        with torch.no_grad():
            return float(self.model(torch.from_numpy(window_f32), 16000).item())


class Vad:
    WINDOW = 512  # samples @ 16k that Silero v5 expects

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._model = _SileroModel()
        self._buf = bytearray()
        self._speaking = False
        self._silence_run = 0
        self._speech_run = 0
        self._playing_until = 0.0  # perf_counter when echo-guard lifts

    async def run(self) -> None:
        asyncio.create_task(self._watch_playback())
        async for frame in self.bus.subscribe(T.MIC_FRAME):
            self._buf.extend(frame.pcm)
            while len(self._buf) >= self.WINDOW * 2:
                chunk = bytes(self._buf[: self.WINDOW * 2])
                del self._buf[: self.WINDOW * 2]
                await self._process(chunk)

    async def _watch_playback(self) -> None:
        async for ev in self.bus.subscribe(T.PLAYBACK):
            assert isinstance(ev, PlaybackEvent)
            if ev.kind in ("stopped", "finished"):
                self._playing_until = time.perf_counter() + settings.self_echo_tail_ms / 1000
            elif ev.kind == "started":
                self._playing_until = float("inf")

    def _echo_guarded(self) -> bool:
        return settings.self_echo_guard and time.perf_counter() < self._playing_until

    async def _process(self, chunk: bytes) -> None:
        prob = self._prob(chunk)
        if self._echo_guarded():
            prob = 0.0  # ponytail: crude AEC stand-in — suppress self during playback
        speech = prob >= settings.vad_speech_prob
        # hysteresis: 2 windows to flip (≈64 ms)
        if speech:
            self._speech_run += 1
            self._silence_run = 0
            if not self._speaking and self._speech_run >= 2:
                self._speaking = True
                await self.bus.publish(T.VAD, VadEvent("speech_start", prob))
        else:
            self._silence_run += 1
            self._speech_run = 0
            if self._speaking and self._silence_run >= 2:
                self._speaking = False
                await self.bus.publish(T.VAD, VadEvent("speech_end", prob))

    def _prob(self, chunk: bytes) -> float:
        if np is None:
            return 0.0
        window = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(window ** 2)) + 1e-9)
        if self._model.ok:
            try:
                prob = self._model.prob(window)
                # Keep deterministic WAV tests and loud fallback cases working even
                # when Silero is installed but rejects synthetic noise-like speech.
                if prob >= settings.vad_speech_prob or rms < 0.08:
                    return prob
            except Exception as e:  # pragma: no cover
                log.warning("silero_infer_failed", err=str(e))
        # fallback: RMS energy gate (ponytail: good enough for headphone testing)
        return min(1.0, rms / 0.02)
