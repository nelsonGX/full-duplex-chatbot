"""Conversation state + cached-prefix assembly for Anthropic prompt caching.

Prompt layout (per spec §3.5):
  [cached: system persona + behavior rules]     <- stable, one cache breakpoint
  [cached: conversation history]                <- grows slowly, second breakpoint
  [uncached tail: recent perception events + current partial]
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import settings

PERSONA = f"""You are {settings.robot_name}, a humanoid robot participating in a room with people.
You speak like a human participant: brief, natural, warm. You are not a request/response
assistant — you are one voice among several. Rules:
- Only speak when addressed. If two people are talking to each other, stay silent.
- Keep replies short and speakable (one to three sentences). No markdown, no lists.
- If you were interrupted, acknowledge naturally and don't repeat what the user already heard.
- Never invent that you did something you didn't."""


@dataclass
class Turn:
    role: str          # "user" | "assistant"
    text: str
    truncated: bool = False


@dataclass
class Context:
    history: list[Turn] = field(default_factory=list)
    perception_tail: list[str] = field(default_factory=list)  # recent delta events (gaze etc.)

    def add_user(self, text: str) -> None:
        self.history.append(Turn("user", text))

    def add_assistant(self, text: str, truncated: bool = False, heard: str = "") -> None:
        self.history.append(Turn("assistant", text, truncated))
        if truncated:
            # Inject exactly what the user actually heard (spec §4 barge-in).
            marker = f"[assistant was interrupted; user heard only: '{heard.strip()}']"
            self.history.append(Turn("user", marker))

    def add_perception(self, event: str) -> None:
        self.perception_tail.append(event)
        del self.perception_tail[:-10]  # keep last 10 deltas only — protects the prefix cache

    def system_blocks(self) -> list[dict]:
        """Cacheable system prompt block."""
        return [{"type": "text", "text": PERSONA, "cache_control": {"type": "ephemeral"}}]

    def message_blocks(self, current_partial: str | None) -> list[dict]:
        """Messages list. History gets a cache breakpoint on its last block; the
        volatile tail (perception + live partial) is left uncached."""
        msgs: list[dict] = []
        for t in self.history:
            msgs.append({"role": t.role, "content": t.text})
        if msgs:
            # cache breakpoint at end of stable history
            last = msgs[-1]
            last["content"] = [{"type": "text", "text": last["content"],
                                "cache_control": {"type": "ephemeral"}}]
        # uncached tail
        tail = ""
        if self.perception_tail:
            tail += "[perception] " + "; ".join(self.perception_tail) + "\n"
        if current_partial:
            tail += current_partial
        if tail:
            msgs.append({"role": "user", "content": tail})
        elif not msgs:
            msgs.append({"role": "user", "content": "(silence)"})
        return msgs
