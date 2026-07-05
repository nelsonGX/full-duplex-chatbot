"""Voice Activity Projection (Ekstedt/Skantze) continuous turn-taking.

Runs the *pretrained* VAP model (inokoj/VAP-Realtime) as a continuous ~20 Hz
predictor of near-future voice activity. Where Smart Turn fires once after a
silence, VAP projects the user *yielding the floor* before the silence lands, so
the robot can take its turn with human-like timing.

v1 scope: predicts turn-end during the USER's turn (ch0 = mic, ch1 = silent
listener — the true state while the robot listens, and exactly VAP's training
regime). Emits on the existing T.TURN_END topic, so nothing downstream changes.

Deferred (needs the robot's own audio on ch1, sample-aligned with the
echo-guarded mic — the AEC/alignment problem this app punts on): VAP-driven
barge-in *while the robot speaks*. The 300 ms VAD barge in floor.py covers it.
Seam is marked below (`self._playing`).

Degrades like vad/turn: if the package or weights aren't present, it logs and
no-ops — the silence + Smart Turn path still runs.
"""
from __future__ import annotations

import asyncio
import time

from .bus import EventBus
from .config import settings
from .events import PlaybackEvent, T, TurnEndPredicted
from .logging_setup import get_logger

log = get_logger("vap")

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

def turn_shift_edge(p_shift: float, threshold: float, latched: bool,
                    hysteresis: float = 0.1) -> tuple[bool, bool]:
    """Edge-trigger: emit once when p_shift crosses up, re-arm after it drops.

    Returns (emit_now, new_latched). Keeps a continuous 20 Hz signal from
    spamming T.TURN_END — one turn-end per predicted yield.
    """
    if not latched and p_shift >= threshold:
        return True, True
    if latched and p_shift < threshold - hysteresis:
        return False, False
    return False, latched


class _VapModel:
    """Loads the pretrained VAP model + CPC encoder (vap_realtime, the 'maai' fork).

    load_vap_model() only fetches weights from HF, and its repo currently 404s —
    but the .pt files ship in the clone under asset/. We swap the loader for a
    local torch.load and otherwise use vap_realtime's own construction path.
    """

    def __init__(self) -> None:
        self.ok = False
        self.m = None
        self.win = 16000 // settings.vap_frame_rate + 320  # audio_frame_size fallback
        try:
            import torch
            import vap_realtime.model as vm

            device = settings.vap_device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"

            def _local_loader(mode, frame_rate, context_len_sec, language,
                              _dev="cpu", cache_dir=None, force_download=False):
                return torch.load(settings.vap_model_path, map_location=torch.device(device))

            vm.load_vap_model = _local_loader  # bypass the broken HF download
            self.m = vm.Vap(
                mode=settings.vap_mode, frame_rate=settings.vap_frame_rate,
                context_len_sec=settings.vap_context_len_sec, language=settings.vap_language,
                cpc_model=settings.vap_cpc_path, device=device,
            )
            self.m.CALC_PROCESS_TIME_INTERVAL = 10**18  # silence its periodic stdout print (TUI)
            self.win = int(self.m.audio_frame_size)
            self.ok = True
            log.info("vap_loaded", mode=settings.vap_mode, lang=settings.vap_language,
                     frame_rate=settings.vap_frame_rate, win=self.win, device=device)
        except Exception as e:  # pragma: no cover
            log.warning("vap_unavailable", err=str(e),
                        note="clone inokoj/VAP-Realtime + pip install -e .; falls back to Smart Turn")

    def predict(self, x1, x2) -> tuple[float, float]:
        """One VAP step (sync; run under to_thread). Returns (p_shift_to_robot, p_shift_to_user)."""
        self.m.process_vap(x1.tolist(), x2.tolist())
        p_future = self.m.get_result()["p_future"]  # [P(user holds), P(robot holds)], drains queue
        return float(p_future[1]), float(p_future[0])


class VapDetector:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._model = _VapModel()
        self._playing = False
        self._play_until = 0.0
        self._latched = False

    async def run(self) -> None:
        if not self._model.ok or np is None:
            log.info("vap_disabled")
            return
        asyncio.create_task(self._watch_playback())
        win = self._model.win
        step = 16000 // settings.vap_frame_rate          # new samples per VAP frame
        ch0 = np.zeros(win, dtype=np.float32)            # user (mic)
        ch1 = np.zeros(win, dtype=np.float32)            # listener — silent in v1
        acc = bytearray()
        async for frame in self.bus.subscribe(T.MIC_FRAME):
            acc.extend(frame.pcm)
            while len(acc) >= step * 2:
                raw = bytes(acc[: step * 2])
                del acc[: step * 2]
                new = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if self._echo():
                    new = np.zeros(step, dtype=np.float32)  # don't feed self-echo
                ch0 = np.concatenate([ch0[step:], new])     # slide 320-sample context + new
                await self._step(ch0, ch1)

    async def _watch_playback(self) -> None:
        async for ev in self.bus.subscribe(T.PLAYBACK):
            assert isinstance(ev, PlaybackEvent)
            if ev.kind == "started":
                self._playing = True
                self._play_until = float("inf")
            else:  # stopped / finished
                self._playing = False
                self._play_until = time.perf_counter() + settings.self_echo_tail_ms / 1000

    def _echo(self) -> bool:
        return self._playing or time.perf_counter() < self._play_until

    async def _step(self, ch0, ch1) -> None:
        t0 = time.perf_counter_ns()
        try:
            # ~27 ms/step on CPU — offload so the event loop keeps ticking.
            p_shift, _p_barge = await asyncio.to_thread(self._model.predict, ch0, ch1)
        except Exception as e:  # pragma: no cover
            log.warning("vap_infer_failed", err=str(e))
            return
        # Seam for deferred barge-in: while the robot speaks, _p_barge is the
        # user's floor-taking prob — wire it into floor._barge_check when ch1
        # carries the robot's own (aligned) audio. Until then, only act on the
        # user's turn.
        if self._echo():
            return
        emit, self._latched = turn_shift_edge(p_shift, settings.vap_shift_threshold, self._latched)
        if emit:
            ms = (time.perf_counter_ns() - t0) / 1e6
            log.info("turn_end", confidence=round(p_shift, 3), infer_ms=round(ms, 1), model="vap")
            await self.bus.publish(T.TURN_END, TurnEndPredicted(p_shift))


def _demo() -> None:
    """Self-check for the edge-trigger — one turn-end per predicted yield, re-arms."""
    latched = False
    emits = []
    for p in [0.1, 0.3, 0.65, 0.7, 0.4, 0.2, 0.8]:  # up-cross, hold, drop, up-cross
        emit, latched = turn_shift_edge(p, 0.6, latched)
        emits.append(emit)
    assert emits == [False, False, True, False, False, False, True], emits
    print("vap edge-trigger ok")


if __name__ == "__main__":
    _demo()
