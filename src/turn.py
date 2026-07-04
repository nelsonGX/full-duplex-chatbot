"""Smart Turn v3 semantic endpointing (pipecat-ai/smart-turn-v3).

Buffers utterance audio between VAD speech_start/end, runs the turn model on the
waveform, emits TurnEndPredicted{confidence}. Falls back to a silence-timeout
baseline when the model isn't installed. Inference time is logged either way.
"""
from __future__ import annotations

import time
from functools import lru_cache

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
            model_input = self.sess.get_inputs()[0]
            self._in = model_input.name
            self._input_shape = model_input.shape
            self.ok = True
            log.info("smart_turn_loaded", providers=self.sess.get_providers())
        except Exception as e:  # pragma: no cover
            log.warning("smart_turn_unavailable", err=str(e), note="silence-timeout baseline")

    def predict(self, audio_f32) -> float:
        model_input = self._prepare_input(audio_f32)
        out = self.sess.run(None, {self._in: model_input})
        p = float(np.asarray(out[0]).reshape(-1)[-1])
        return 1.0 / (1.0 + pow(2.718281828, -p)) if not (0.0 <= p <= 1.0) else p

    def _prepare_input(self, audio_f32):
        shape = getattr(self, "_input_shape", [])
        rank = len(shape)
        audio = audio_f32[-settings.input_sample_rate * 8:]
        if rank == 3:
            n_mels = _shape_dim(shape, 1, 80)
            n_frames = _shape_dim(shape, 2, 800)
            features = _log_mel_spectrogram(audio, n_mels=n_mels, n_frames=n_frames)
            return features[None, :, :].astype("float32")
        return audio[None, :].astype("float32")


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


def _shape_dim(shape, index: int, default: int) -> int:
    try:
        value = shape[index]
        return int(value) if isinstance(value, int) and value > 0 else default
    except Exception:
        return default


def _log_mel_spectrogram(
    audio_f32,
    *,
    n_mels: int,
    n_frames: int,
    sample_rate: int = 16000,
):
    """Whisper-style log-mel features for Smart Turn's Whisper encoder."""
    audio = np.asarray(audio_f32, dtype=np.float32)
    target_samples = n_frames * 160
    if audio.size > target_samples:
        audio = audio[-target_samples:]
    elif audio.size < target_samples:
        audio = np.pad(audio, (0, target_samples - audio.size))

    n_fft = 400
    hop = 160
    if audio.size >= 2:
        padded = np.pad(audio, (n_fft // 2, n_fft // 2), mode="reflect")
    else:
        padded = np.pad(audio, (n_fft // 2, n_fft // 2), mode="constant")

    frame_count = 1 + (len(padded) - n_fft) // hop
    strides = (padded.strides[0] * hop, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(frame_count, n_fft), strides=strides, writeable=False
    )
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    spectrum = np.fft.rfft(frames * window, n=n_fft, axis=1)
    magnitudes = (np.abs(spectrum) ** 2).T[:, :-1]

    mel_spec = _mel_filters(sample_rate, n_fft, n_mels) @ magnitudes
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[:, :n_frames].astype(np.float32)


@lru_cache(maxsize=8)
def _mel_filters(sample_rate: int, n_fft: int, n_mels: int):
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_points = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sample_rate / 2.0), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    ramps = hz_points[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / (hz_points[1:-1] - hz_points[:-2])[:, None]
    upper = ramps[2:] / (hz_points[2:] - hz_points[1:-1])[:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_points[2:n_mels + 2] - hz_points[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _hz_to_mel(freq):
    freq = np.asanyarray(freq, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3
    mels = (freq - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_mels = np.empty_like(freq, dtype=np.float64)
    log_t = freq >= min_log_hz
    log_mels[log_t] = min_log_mel + np.log(freq[log_t] / min_log_hz) / logstep
    log_mels[~log_t] = mels[~log_t]
    return log_mels


def _mel_to_hz(mels):
    mels = np.asanyarray(mels, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_freqs = min_log_hz * np.exp(logstep * (mels - min_log_mel))
    return np.where(mels >= min_log_mel, log_freqs, freqs)

