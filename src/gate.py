"""Addressee gate (spec section 5). Haiku over a rolling ~30 s event window -> strict JSON.

Conservative bias: butting into a human-human conversation is worse than missing
being addressed. With no name mention, no gaze, and no recent robot turn,
addressed_to_me is capped below the respond threshold. Invalid JSON is retried once, then falls back
to a local heuristic. `quick_addressed()` is a no-LLM signal the floor uses to
decide whether to *speculate* during partials (the real decision waits for Haiku).
"""
from __future__ import annotations

import json
import re
import time
from collections import deque

from pydantic import BaseModel, ValidationError

from .bus import EventBus
from .config import settings
from .cognition import is_material, similarity
from .events import GateDecision, GazeEvent, PlaybackEvent, T, TranscriptFinal, TranscriptPartial
from .logging_setup import get_logger

log = get_logger("gate")


def _has_english_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text) for word in words)

_SYSTEM = f"""You decide whether the last utterance in a room is addressed to {settings.robot_name},
a robot participant in the conversation. Output ONLY minified JSON, no prose:
{{"addressed_to_me": <0..1>, "action": "respond|backchannel|continue_listening|ignore", "reason": "<short>"}}
Rules:
- You are a participant in the room, but you should only speak when there is evidence that
  the utterance is directed at you or openly invites you to answer.
- Two humans clearly talking to each other (back-and-forth, facing each other) = ignore.
  General remarks, status updates, travel stories, and narrative statements are ignore unless
  your name, gaze, a direct question/request, or recent robot turn makes you the target.
- False positives are worse than false negatives. Err toward listening when uncertain.
- Signals for being addressed (any one is enough):
  * Your name ("{settings.robot_name}") or wake words
  * A direct question or request (who, what, how, why, where, when, can you, what do you, etc.)
  * A request for help, explanation, or information
  * Someone greeting you or the room
  * Continuation after you just spoke (within ~5 seconds)
Examples:
- "Today I went to many places; I just got back from Shanghai." => ignore
- "\u4eca\u5929\u53bb\u4e86\u597d\u591a\u5730\u65b9\u554a\uff0c\u521a\u4ece\u4e0a\u6d77\u56de\u6765\u3002" => ignore
- "\u4f60\u6709\u542c\u5230\u6211\u521a\u521a\u8bf4\u4ec0\u4e48\u5417\uff1f" => respond"""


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
        has_question_word = any(x in low for x in (
            "what", "how", "who", "where", "when", "why", "which",
            "\u4ec0\u9ebc", "\u4ec0\u4e48", "\u600e\u9ebc", "\u600e\u4e48", "\u8ab0", "\u8c01",
            "\u54ea\u88e1", "\u54ea\u91cc", "\u54ea\u500b", "\u54ea\u4e2a", "\u70ba\u5565",
            "\u4e3a\u5565", "\u4f55\u6642", "\u4f55\u65f6",
        ))
        has_question_marker = any(x in low for x in ("?", "\uff1f", "\u55ce", "\u5417"))
        if any(x in low for x in ("\u6ca1\u4ec0\u4e48", "\u6c92\u4ec0\u9ebc", "\u6ca1\u5565")):
            has_question_word = False
        has_you = any(x in low for x in ("you", "\u4f60", "\u59b3", "\u60a8"))
        greeting = _has_english_word(low, ("hello", "hi", "hey")) or any(x in low for x in (
            "\u4f60\u597d", "\u60a8\u597d", "\u55e8", "\u54c8\u56c9", "\u54c8\u56c9",
        ))
        request = any(x in low for x in (
            "can you", "could you", "would you", "what do you", "how are",
            "help", "tell me", "show me", "explain", "what is", "what's",
            "how do", "how's", "i need", "i want",
            "\u80fd\u4e0d\u80fd", "\u53ef\u4e0d\u53ef\u4ee5", "\u5e6b", "\u5e2e",
            "\u544a\u8a34", "\u544a\u8bc9", "\u6559\u6211", "\u89e3\u91cb", "\u89e3\u91ca",
        ))
        opinion_or_ability = any(x in low for x in (
            "\u53ef\u4ee5", "\u80fd", "\u89ba\u5f97", "\u89c9\u5f97", "\u559c\u6b61", "\u559c\u6b22",
        ))
        attention = (
            _has_english_word(low, ("hey", "listen", "um"))
            or any(x in low for x in (
                "ok so", "so uh",
                "\u90a3\u500b", "\u90a3\u4e2a", "\u6b38", "\u8bf6", "\u5582",
            ))
        )
        return (
            has_question_word
            or has_question_marker
            or greeting
            or request
            or (attention and has_question_word)
            or (has_you and (has_question_word or request or opinion_or_ability))
        )

    def quick_addressed(self, text: str) -> bool:
        """Cheap local signal for buffered speculation/precomputed gating."""
        recent_turn = (time.perf_counter() - self._robot_spoke_at) < settings.continuation_window_s
        return (
            self._has_wake_name(text)
            or self._gaze_on
            or recent_turn
            or self._looks_like_direct_prompt(text)
        )

    def _fast_decision(self, text: str) -> GateDecision | None:
        recent_turn = (time.perf_counter() - self._robot_spoke_at) < settings.continuation_window_s
        direct = self._looks_like_direct_prompt(text)
        if self._has_wake_name(text):
            return GateDecision(0.9, "respond", "wake-name (fast gate)")
        if self._gaze_on and direct:
            return GateDecision(0.85, "respond", "gaze plus direct prompt (fast gate)")
        if recent_turn:
            return GateDecision(0.8, "respond", "continuation after robot speech (fast gate)")
        if direct:
            return GateDecision(0.7, "respond", "direct prompt (fast gate)")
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
                    # Put the robot's own turn in the window so Haiku can see
                    # "continuation after you just spoke" instead of judging the
                    # user's reply in isolation as self-talk.
                    if ev.words_spoken:
                        self._window.append(
                            (time.perf_counter(), f"{settings.robot_name}: {ev.words_spoken}"))

        await asyncio.gather(gaze(), playback())

    def _no_signal(self, text: str) -> bool:
        recent_turn = (time.perf_counter() - self._robot_spoke_at) < settings.continuation_window_s
        return not (
            self._has_wake_name(text)
            or self._gaze_on
            or recent_turn
            or self._looks_like_direct_prompt(text)
        )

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
        client = AsyncAnthropic(api_key=settings.deepseek_api_key, base_url="https://api.deepseek.com/anthropic") if settings.use_deepseek else AsyncAnthropic(api_key=settings.anthropic_api_key)
        prompt = f"Recent events (<=30s):\n{self._window_text()}\n\nDecide for the last user line."
        try:
            msg = await client.messages.create(
                model=settings.gating_model, max_tokens=120,
                system=_SYSTEM, messages=[{"role": "user", "content": prompt}],
            )
            from .metrics import metrics
            metrics.add_usage(settings.gating_model, msg.usage)
            return next((b.text for b in msg.content if b.type == "text"), None)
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
        if (time.perf_counter() - self._robot_spoke_at) < settings.continuation_window_s:
            return GateDecision(0.8, "respond", "continuation (heuristic)")
        if self._looks_like_direct_prompt(text):
            return GateDecision(0.65, "respond", "direct prompt (heuristic)")
        return GateDecision(0.4, "continue_listening", "no signal (heuristic)")
