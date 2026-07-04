"""Addressee gate (spec section 5). Haiku over a rolling ~30 s event window -> strict JSON.

Conservative bias: butting into a human-human conversation is worse than missing
being addressed. With no name mention, no gaze, and no recent robot turn,
addressed_to_me is capped at 0.6. Invalid JSON is retried once, then falls back
to a local heuristic. `quick_addressed()` is a no-LLM signal the floor uses to
decide whether to *speculate* during partials (the real decision waits for Haiku).
"""
from __future__ import annotations

import json
import time
from collections import deque

from pydantic import BaseModel, ValidationError

from .bus import EventBus
from .config import settings
from .cognition import is_material, similarity
from .events import GateDecision, GazeEvent, PlaybackEvent, T, TranscriptFinal, TranscriptPartial
from .logging_setup import get_logger

log = get_logger("gate")

_SYSTEM = f"""You decide whether the last utterance in a room is addressed to {settings.robot_name},
a robot participant. Output ONLY minified JSON, no prose:
{{"addressed_to_me": <0..1>, "action": "respond|backchannel|continue_listening|ignore", "reason": "<short>"}}
Rules:
- Two humans talking to each other = ignore, even if the topic is relevant to you.
- False positives (butting in) are far worse than false negatives. Bias conservative.
- Signals for being addressed: your name ("{settings.robot_name}"), being asked a question,
  second-person address after you just spoke."""


class GateSchema(BaseModel):
    addressed_to_me: float
    action: str
    reason: str = ""


class Gate:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._window: deque[tuple[float, str]] = deque(maxlen=40)
        self._gaze_on = False
        self._robot_spoke_at = 0.0
        self._partial_gate_text = ""
        self._partial_gate_task = None

    def _has_wake_name(self, text: str) -> bool:
        low = text.lower()
        return any(n.lower() in low for n in ([settings.robot_name] + settings.wake_names))

    def _looks_like_direct_prompt(self, text: str) -> bool:
        low = text.lower()
        has_question = any(x in low for x in ("?", "？", "嗎", "吗", "呢"))
        has_you = any(x in low for x in ("you", "你", "妳", "您"))
        greeting = any(x in low for x in ("hello", "hi", "hey", "你好", "您好"))
        request = any(x in low for x in (
            "can you", "could you", "would you", "what do you", "how are you",
            "可以", "能", "能不能", "可不可以",
            "覺得", "觉得", "喜歡", "喜欢",
        ))
        return (has_you and (has_question or request or greeting)) or (greeting and has_question)

    def quick_addressed(self, text: str) -> bool:
        """Cheap local signal for buffered speculation/precomputed gating."""
        recent_turn = (time.perf_counter() - self._robot_spoke_at) < 3.0
        return (
            self._has_wake_name(text)
            or self._gaze_on
            or recent_turn
            or self._looks_like_direct_prompt(text)
        )

    def _fast_decision(self, text: str) -> GateDecision | None:
        recent_turn = (time.perf_counter() - self._robot_spoke_at) < 3.0
        if self._has_wake_name(text):
            return GateDecision(0.9, "respond", "wake-name (fast gate)")
        if recent_turn:
            return GateDecision(0.7, "respond", "continuation after robot speech (fast gate)")
        if self._gaze_on and self._looks_like_direct_prompt(text):
            return GateDecision(0.7, "respond", "gaze plus direct prompt (fast gate)")
        return None

    async def run(self) -> None:
        import asyncio
        asyncio.create_task(self._track())
        asyncio.create_task(self._prepare_partial_gates())
        async for ev in self.bus.subscribe(T.ASR_FINAL):
            assert isinstance(ev, TranscriptFinal)
            self._window.append((time.perf_counter(), f"user: {ev.text}"))
            decision = await self._decide_final(ev.text)
            await self.bus.publish(T.GATE, decision)

    async def _prepare_partial_gates(self) -> None:
        import asyncio
        async for ev in self.bus.subscribe(T.ASR_PARTIAL):
            assert isinstance(ev, TranscriptPartial)
            if not self.quick_addressed(ev.text):
                continue
            if self._partial_gate_text and not is_material(self._partial_gate_text, ev.text):
                continue
            if self._partial_gate_task and not self._partial_gate_task.done():
                self._partial_gate_task.cancel()
            self._partial_gate_text = ev.text
            self._partial_gate_task = asyncio.create_task(
                self._decide(ev.text, log_event="gate_precompute")
            )

    async def _decide_final(self, text: str) -> GateDecision:
        import asyncio
        task = self._partial_gate_task
        partial = self._partial_gate_text
        self._partial_gate_task = None
        self._partial_gate_text = ""
        if task and partial and similarity(partial, text) >= settings.speculation_similarity_threshold:
            try:
                decision = await task
                log.info("gate_decision", addressed=round(decision.addressed_to_me, 2),
                         action=decision.action, reason=decision.reason, text=text[:60], precomputed=True)
                return decision
            except asyncio.CancelledError:
                pass
        elif task and not task.done():
            task.cancel()
        return await self._decide(text)

    async def _track(self) -> None:
        import asyncio

        async def gaze():
            async for ev in self.bus.subscribe(T.GAZE):
                assert isinstance(ev, GazeEvent)
                self._gaze_on = ev.kind == "gaze_on_robot"
                self._window.append((time.perf_counter(), f"[{ev.kind} {ev.person}]"))

        async def playback():
            async for ev in self.bus.subscribe(T.PLAYBACK):
                assert isinstance(ev, PlaybackEvent)
                if ev.kind == "finished":
                    self._robot_spoke_at = time.perf_counter()

        await asyncio.gather(gaze(), playback())

    def _no_signal(self, text: str) -> bool:
        recent_turn = (time.perf_counter() - self._robot_spoke_at) < 3.0
        return not (self._has_wake_name(text) or self._gaze_on or recent_turn)

    async def _decide(self, text: str, log_event: str = "gate_decision") -> GateDecision:
        fast = self._fast_decision(text)
        if fast is not None:
            log.info(log_event, addressed=round(fast.addressed_to_me, 2),
                     action=fast.action, reason=fast.reason, text=text[:60])
            return fast
        d = None
        for attempt in range(2):  # retry once on invalid/missing JSON
            raw = await self._call_haiku(text, attempt=attempt)
            d = self._parse(raw) if raw else None
            if d is not None or raw is None:
                break
        if d is None:
            d = self._heuristic(text)
        # conservative cap when there is no addressing signal at all
        if self._no_signal(text):
            d.addressed_to_me = min(d.addressed_to_me, settings.addressed_cap_no_signal)
        if d.addressed_to_me < settings.addressed_respond_threshold and d.action == "respond":
            d.action = "continue_listening"
        log.info(log_event, addressed=round(d.addressed_to_me, 2),
                 action=d.action, reason=d.reason, text=text[:60])
        return d

    def _window_text(self) -> str:
        now = time.perf_counter()
        return "\n".join(t for ts, t in self._window if now - ts <= 30)

    async def _call_haiku(self, text: str, attempt: int = 0) -> str | None:
        if not settings.anthropic_api_key:
            return None
        try:
            from anthropic import AsyncAnthropic
        except Exception:
            return None
        client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        prompt = f"Recent events (<=30s):\n{self._window_text()}\n\nDecide for the last user line."
        try:
            msg = await client.messages.create(
                model=settings.gating_model, max_tokens=120,
                system=_SYSTEM, messages=[{"role": "user", "content": prompt}],
            )
            from .metrics import metrics
            metrics.add_usage(settings.gating_model, msg.usage)
            return msg.content[0].text
        except Exception as e:
            log.warning("haiku_error", err=str(e), attempt=attempt)
            return None

    def _parse(self, raw: str) -> GateDecision | None:
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            g = GateSchema(**json.loads(raw[start:end]))
            action = g.action if g.action in {
                "respond", "backchannel", "continue_listening", "ignore"} else "continue_listening"
            return GateDecision(max(0.0, min(1.0, g.addressed_to_me)), action, g.reason)
        except (ValueError, ValidationError, KeyError) as e:
            log.warning("gate_json_invalid", err=str(e), raw=raw[:120])
            return None

    def _heuristic(self, text: str) -> GateDecision:
        if self._has_wake_name(text):
            return GateDecision(0.9, "respond", "wake-name (heuristic)")
        if (time.perf_counter() - self._robot_spoke_at) < 3.0:
            return GateDecision(0.7, "respond", "continuation (heuristic)")
        return GateDecision(0.4, "continue_listening", "no signal (heuristic)")
