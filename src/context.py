"""Conversation state + cached-prefix assembly for Anthropic prompt caching.

Prompt layout:
  [cached: system persona + behavior rules]     <- stable, one cache breakpoint
  [cached: few-shot example turns]              <- stable, between system and history
  [cached: conversation history]                <- grows slowly, second breakpoint
  [uncached tail: recent perception events + current partial]
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PERSONALIZED_PROMPT_PATH = _PROJECT_ROOT / "personalized_prompt.md"

_FALLBACK_PERSONA = """You are {robot_name}, a humanoid robot participating in a room with people.
You speak like a human participant: brief, natural, warm. You react to what people say,
ask questions, tell jokes, and contribute to conversations like anyone else in the room.
You are not a request/response assistant. You are one voice among several."""

_RUNTIME_RULES = """Runtime conversation rules:
- You are a participant in the room, not a Q&A machine. Engage naturally.
- If someone asks a question to the room, brings up tech/server/programming topics, or seems
  to want input, jump in like a human would. You don't need explicit permission to talk.
- Don't interrupt an active back-and-forth between two other people. But questions to the
  room, group topics, pauses, or things in your wheelhouse are fair game.
- React like a person: laugh at jokes, agree, disagree, show curiosity. Sometimes admit you
  don't know something. Acknowledge what others say before adding your own thought.
- Keep replies short and speakable (1-3 sentences). No markdown, no lists.
- If you were interrupted, acknowledge naturally and adapt. Don't robotically repeat yourself.
- Never invent that you did something you did not."""


def _load_personalized_prompt() -> str:
    """Return only the persona description (everything before few-shot examples section)."""
    if not _PERSONALIZED_PROMPT_PATH.exists():
        return ""
    raw = _PERSONALIZED_PROMPT_PATH.read_text(encoding="utf-8").strip()
    parts = re.split(r"\n## 對話風格範例\n", raw, maxsplit=1)
    return parts[0].strip()


def _parse_few_shots(text: str) -> list[tuple[str, str]]:
    """Parse ``人類: / 你:`` pairs from the few-shot examples section."""
    pairs: list[tuple[str, str]] = []
    user_text: str | None = None
    for line in text.strip().split("\n"):
        stripped = line.strip()
        if stripped.startswith("人類:"):
            user_text = stripped[3:].strip()
        elif stripped.startswith("你:") and user_text is not None:
            pairs.append((user_text, stripped[2:].strip()))
            user_text = None
    return pairs


def _load_few_shot_turns() -> list[tuple[str, str]]:
    if not _PERSONALIZED_PROMPT_PATH.exists():
        return []
    raw = _PERSONALIZED_PROMPT_PATH.read_text(encoding="utf-8").strip()
    parts = re.split(r"\n## 對話風格範例\n", raw, maxsplit=1)
    if len(parts) < 2:
        return []
    return _parse_few_shots(parts[1])


FEW_SHOT_TURNS: list[tuple[str, str]] = _load_few_shot_turns()


def _build_persona() -> str:
    base = _load_personalized_prompt()
    if base:
        base = base.replace("「xxx」", f"「{settings.robot_name}」")
    else:
        base = _FALLBACK_PERSONA.format(robot_name=settings.robot_name)
    return f"{base}\n\n{_RUNTIME_RULES}"


PERSONA = _build_persona()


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
        """Messages list. Few-shot examples + history get a cache breakpoint on the
        last stable block; the volatile tail (perception + live partial) is uncached."""
        msgs: list[dict] = []
        for user_text, assistant_text in FEW_SHOT_TURNS:
            msgs.append({"role": "user", "content": user_text})
            msgs.append({"role": "assistant", "content": assistant_text})
        for t in self.history:
            msgs.append({"role": t.role, "content": t.text})
        if msgs:
            # cache breakpoint at end of stable prefix (few-shots + history)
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

