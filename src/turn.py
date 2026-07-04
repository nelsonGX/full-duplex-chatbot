"""Smart Turn v3 semantic endpointing (pipecat-ai/smart-turn-v3).

Buffers utterance audio between VAD speech_start/end, runs the turn model on the
waveform, emits TurnEndPredicted{confidence}. Falls back to a silence-timeout
baseline when the model isn't installed. Inference time is logged either way.
"""
from __future__ import annotations

import time

from .bus import EventBus
from .config import settings
from .events import T, TurnEndPredicted, VadEvent
from .logging_setup import get_logger

log = get_logger("turn")

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


class _SmartTurn:
    """Loads Smart Turn v3 (ONNX) if available; predict() returns P(turn ended)."""

    def __init__(self) -> None:
        self.ok = False
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.0.onnx")
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self._in = self.sess.get_inputs()[0].name
            self.ok = True
            log.info("smart_turn_loaded", providers=self.sess.get_providers())
        except Exception as e:  # pragma: no cover
            log.warning("smart_turn_unavailable", err=str(e), note="silence-timeout baseline")

    def predict(self, audio_f32) -> float:
        # model expects up to 8 s @ 16k mono float32
        audio = audio_f32[-16000 * 8:]
        out = self.sess.run(None, {self._in: audio[None, :].astype("float32")})
        p = float(np.asarray(out[0]).reshape(-1)[-1])
        return 1.0 / (1.0 + pow(2.718281828, -p)) if not (0.0 <= p <= 1.0) else p


class TurnDetector:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._model = _SmartTurn()
        self._buf = bytearray()
        self._collecting = False

    async def run(self) -> None:
        import asyncio
        asyncio.create_task(self._collect_frames())
        async for ev in self.bus.subscribe(T.VAD):
            assert isinstance(ev, VadEvent)
            if ev.kind == "speech_start":
                self._buf.clear()
                self._collecting = True
            elif ev.kind == "speech_end":
                self._collecting = False
                await self._predict()

    async def _collect_frames(self) -> None:
        async for frame in self.bus.subscribe(T.MIC_FRAME):
            if self._collecting:
                self._buf.extend(frame.pcm)
                del self._buf[: max(0, len(self._buf) - 16000 * 2 * 8)]  # cap 8 s

    async def _predict(self) -> None:
        t0 = time.perf_counter_ns()
        conf = self._infer()
        ms = (time.perf_counter_ns() - t0) / 1e6
        log.info("turn_end", confidence=round(conf, 3), infer_ms=round(ms, 1),
                 model="smart-turn-v3" if self._model.ok else "silence-baseline")
        await self.bus.publish(T.TURN_END, TurnEndPredicted(conf))

    def _infer(self) -> float:
        if self._model.ok and np is not None and self._buf:
            try:
                audio = np.frombuffer(bytes(self._buf), dtype=np.int16).astype(np.float32) / 32768.0
                return self._model.predict(audio)
            except Exception as e:  # pragma: no cover
                log.warning("smart_turn_infer_failed", err=str(e))
        # silence-timeout baseline: VAD already saw ~64 ms silence, treat as likely end
        return 0.7
