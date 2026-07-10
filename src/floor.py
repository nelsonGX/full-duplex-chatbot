"""Floor controller (spec section 4). The robot's manners live here.

States: IDLE -> LISTENING -> PREPARING (speculating) -> SPEAKING -> YIELDING.

- Speculate on material partials once a cheap addressing signal is present.
- On turn end + gate=respond, finalize speculation and speak clause-by-clause.
- Barge-in: user speech >=300 ms while SPEAKING -> finish current clause, cancel
  the rest, inject "[assistant was interrupted; user heard only: '...']".
- Backchannel-in ("mm", "yeah", <700 ms) while SPEAKING -> keep speaking.
- Ignore: gate addressed_to_me < 0.5 -> stay LISTENING, log, TUI shows it.
- Near-simultaneous start (<=250 ms into our turn) -> robot yields (subordinate).
"""
from __future__ import annotations

import asyncio
import time

from .bus import EventBus
from .config import settings
from .context import Context
from .events import (BargeIn, FloorState, GateDecision, SpeechChunk, T,
                     TranscriptFinal, TranscriptPartial, TurnEndPredicted, VadEvent)
from .gate import Gate
from .logging_setup import get_logger
from .metrics import metrics
from .tts import TTSProvider

log = get_logger("floor")

_BACKCHANNELS = {"mm", "mmm", "mhm", "mm-hm", "uh-huh", "yeah", "yep", "yes", "ok",
                 "okay", "right", "sure", "嗯", "喔", "哦", "對", "嗯嗯"}


def is_backchannel(text: str) -> bool:
    t = text.strip().lower().strip(".,!?。")
    return t in _BACKCHANNELS


_REALTIME_BYTES_PER_MS = 48


class Floor:
    IDLE, LISTENING, PREPARING, SPEAKING, YIELDING = "IDLE", "LISTENING", "PREPARING", "SPEAKING", "YIELDING"

    def __init__(
        self,
        bus: EventBus,
        ctx: Context,
        gate: Gate,
        speculator,
        tts: TTSProvider,
        player,
        realtime=None,
    ) -> None:
        self.bus = bus
        self.ctx = ctx
        self.gate = gate
        self.spec = speculator
        self.tts = tts
        self.player = player
        self.realtime = realtime
        self.state = self.IDLE

        # per-turn latches
        self._final: str | None = None
        self._gate: GateDecision | None = None
        self._turn_conf: float = 0.0
        self._turn_ready = False

        # speaking/barge tracking
        self._user_speaking = False
        self._last_partial = ""
        self._speak_task: asyncio.Task | None = None
        self._barge = False
        self._speak_started_at = 0.0
        self._spoken: list[str] = []
        self._turn_id = 0
        self._realtime_played_ms = 0

    async def _set_state(self, s: str) -> None:
        if s != self.state:
            self.state = s
            await self.bus.publish(T.FLOOR_STATE, FloorState(s))
            log.info("floor_state", state=s)

    async def run(self) -> None:
        await self._set_state(self.LISTENING)
        await asyncio.gather(
            self._on_vad(), self._on_partial(), self._on_final(),
            self._on_turn(), self._on_gate(),
        )

    # ---- perception handlers ----
    async def _on_vad(self) -> None:
        async for ev in self.bus.subscribe(T.VAD):
            assert isinstance(ev, VadEvent)
            if ev.kind == "speech_start":
                self._user_speaking = True
                if self.state == self.SPEAKING:
                    asyncio.create_task(self._barge_check(time.perf_counter()))
            else:
                self._user_speaking = False

    async def _on_partial(self) -> None:
        async for ev in self.bus.subscribe(T.ASR_PARTIAL):
            assert isinstance(ev, TranscriptPartial)
            self._last_partial = ev.text
            if self.state in (self.LISTENING, self.PREPARING) and self.gate.quick_addressed(ev.text):
                await self._set_state(self.PREPARING)
                if self.realtime is None:
                    await self.spec.on_partial(ev.text)  # materiality-filtered inside

    async def _on_final(self) -> None:
        async for ev in self.bus.subscribe(T.ASR_FINAL):
            assert isinstance(ev, TranscriptFinal)
            self._final = ev.text
            # An ASR final IS a turn end — the ASR's own endpointer closed the turn.
            # Don't deadlock waiting on the VAD->TurnDetector path (which needs a
            # VAD speech_end the energy fallback may never emit).
            metrics.mark("user_end")
            if not self._turn_ready:
                self._turn_ready = True
            await self._maybe_speak()

    async def _on_turn(self) -> None:
        async for ev in self.bus.subscribe(T.TURN_END):
            assert isinstance(ev, TurnEndPredicted)
            self._turn_conf = ev.confidence
            ready = ev.confidence >= settings.turn_confidence_threshold
            self._turn_ready = (self._turn_ready or ready) if self._final is not None else ready
            await self._maybe_speak()

    async def _on_gate(self) -> None:
        async for ev in self.bus.subscribe(T.GATE):
            assert isinstance(ev, GateDecision)
            self._gate = ev
            await self._maybe_speak()

    # ---- decision ----
    async def _maybe_speak(self) -> None:
        if self.state == self.SPEAKING or self._speak_task:
            return
        if self._final is None or self._gate is None or not self._turn_ready:
            return  # wait for all three: final transcript, gate decision, confident turn end

        gate = self._gate
        addressed = gate.addressed_to_me >= settings.addressed_respond_threshold
        if gate.action == "ignore" or not addressed:
            metrics.ignored_turns += 1
            log.info("turn_ignored", addressed=round(gate.addressed_to_me, 2),
                     reason=gate.reason, text=(self._final or "")[:60])
            await self.bus.publish(T.FLOOR_STATE, FloorState("LISTENING (heard, not addressed to me)"))
            await self._discard_realtime_turn()
            self._reset_turn()
            return
        if gate.action in ("backchannel", "continue_listening"):
            await self._discard_realtime_turn()
            self._reset_turn()
            return

        final_text = self._final
        # Consume the completed turn before speaking. New ASR/gate events can
        # arrive while playback is active; those must remain pending after this
        # response finishes instead of being cleared by the speaking cleanup.
        self._reset_turn()
        self._speak_task = asyncio.create_task(self._speak(final_text))

    def _reset_turn(self) -> None:
        self._final = None
        self._gate = None
        self._turn_ready = False

    async def _discard_realtime_turn(self) -> None:
        if self.realtime is None:
            return
        try:
            await self.realtime.discard_turn()
        except Exception as exc:
            log.warning('realtime_discard_failed', err=str(exc))

    # ---- speaking ----
    async def _speak(self, final_text: str) -> None:
        await self._set_state(self.SPEAKING)
        self._barge = False
        self._spoken = []
        self._speak_started_at = time.perf_counter()
        self._turn_id += 1
        self._realtime_played_ms = 0
        if self.realtime is not None and await self._try_realtime(final_text):
            heard = ' '.join(self._spoken)
            self.ctx.add_assistant(heard, truncated=self._barge, heard=heard)
            self._speak_task = None
            self._barge = False
            await self._set_state(self.LISTENING)
            await self._maybe_speak()
            return
        first = True
        try:
            finalize_start = time.perf_counter()
            first_clause_recorded = False
            async for clause in self.spec.finalize(final_text):
                if not first_clause_recorded:
                    metrics.record_phase("finalize_to_first_clause", (time.perf_counter() - finalize_start) * 1000)
                    first_clause_recorded = True
                if self._barge:
                    break
                played, first = await self._play_clause(clause, first)
                if played:
                    self._spoken.append(clause)
                    await self.bus.publish(T.SPEECH_CHUNK, SpeechChunk(clause, self._turn_id))
                else:
                    break
        finally:
            heard = " ".join(self._spoken)
            self.ctx.add_assistant(heard, truncated=self._barge, heard=heard)
            self._speak_task = None
            self._barge = False
            await self._set_state(self.LISTENING)
            await self._maybe_speak()

    async def _try_realtime(self, final_text: str) -> bool:
        history_start = len(self.ctx.history)
        self.ctx.add_user(final_text)
        transcript: list[str] = []
        played_bytes = 0
        started = time.perf_counter()
        first = True
        try:
            async for output in self.realtime.respond():
                if output.transcript_delta:
                    transcript.append(output.transcript_delta)
                if not output.pcm:
                    continue
                if self._barge:
                    break
                fut = await self.player.play(output.pcm)
                if first:
                    metrics.record_phase(
                        'realtime_to_first_audio',
                        (time.perf_counter() - started) * 1000,
                    )
                    ms = metrics.measure_from('user_end')
                    if ms is not None:
                        metrics.record_v2v(ms)
                    first = False
                played = await fut
                if not played:
                    break
                played_bytes += len(output.pcm)
                self._realtime_played_ms = round(played_bytes / _REALTIME_BYTES_PER_MS)
        except Exception as exc:
            log.warning('realtime_turn_failed', err=str(exc), fallback='cascade')
            if self._realtime_played_ms == 0:
                del self.ctx.history[history_start:]
                return False

        heard = ''.join(transcript).strip()
        if heard:
            self._spoken.append(heard)
            await self.bus.publish(T.SPEECH_CHUNK, SpeechChunk(heard, self._turn_id))
        return True

    async def _play_clause(self, clause: str, first: bool) -> tuple[bool, bool]:
        """Stream one clause to playback. Returns (fully_played, first_flag)."""
        played_any = False
        synth_start = time.perf_counter()
        streamer = getattr(self.tts, "synth_stream", None)
        if streamer is None:
            async def one_chunk():
                pcm = await self.tts.synth(clause)
                if pcm:
                    yield pcm
            chunks = one_chunk()
        else:
            chunks = streamer(clause)

        async for pcm in chunks:
            if self._barge:
                return False, first
            fut = await self.player.play(pcm)
            if first:
                metrics.record_phase("first_tts_audio", (time.perf_counter() - synth_start) * 1000)
                ms = metrics.measure_from("user_end")
                if ms is not None:
                    metrics.record_v2v(ms)
                first = False
            played = await fut  # resolves when this audio chunk finished or was cancelled
            if not played:
                return False, first
            played_any = True
        return played_any, first

    async def _barge_check(self, started: float) -> None:
        """User started talking while we speak. Decide barge-in vs backchannel."""
        # near-simultaneous start -> yield immediately (subordinate persona)
        if (started - self._speak_started_at) * 1000 <= settings.simultaneous_start_ms:
            await self._do_barge("simultaneous_start")
            return
        await asyncio.sleep(settings.barge_in_ms / 1000)
        if self._barge or self.state != self.SPEAKING:
            return
        # VAD must still be active after the 300 ms window; short acknowledgements
        # and stale ASR partials are not barge-ins.
        dur_ms = (time.perf_counter() - started) * 1000
        if not self._user_speaking:
            if is_backchannel(self._last_partial) and dur_ms < settings.backchannel_max_ms:
                log.info("backchannel_in", text=self._last_partial)
            return
        if is_backchannel(self._last_partial) and dur_ms < settings.backchannel_max_ms:
            log.info("backchannel_in", text=self._last_partial)
            return
        await self._do_barge("barge_in")

    async def _do_barge(self, why: str) -> None:
        self._barge = True
        metrics.barge_ins += 1
        log.info("barge_in", why=why, heard=" ".join(self._spoken)[:80])
        await self.bus.publish(T.BARGE_IN, BargeIn())
        await self._set_state(self.YIELDING)
        await self.player.cancel()  # current clause already finished; drop the rest
        if self.realtime is not None:
            try:
                await self.realtime.cancel(self._realtime_played_ms)
            except Exception as exc:
                log.warning('realtime_cancel_failed', err=str(exc))
