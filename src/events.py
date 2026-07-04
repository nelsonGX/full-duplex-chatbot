"""Typed events + topic names. Every event carries a monotonic ns timestamp."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal


def _now() -> int:
    return time.perf_counter_ns()


# --- topics (the bus is just strings) ---
class T:
    MIC_FRAME = "mic.frame"          # raw int16 audio frames from the mic
    VAD = "vad"                      # VadEvent
    ASR_PARTIAL = "asr.partial"
    ASR_FINAL = "asr.final"
    TURN_END = "turn.end"            # TurnEndPredicted
    GATE = "gate"                    # GateDecision
    SPEECH_CHUNK = "tts.chunk"       # SpeechChunk queued for playback
    BARGE_IN = "floor.bargein"       # BargeIn
    GAZE = "gaze"                    # GazeEvent
    FLOOR_STATE = "floor.state"      # FloorState changes (for TUI)
    PLAYBACK = "playback"            # PlaybackEvent: started/stopped/word


@dataclass(slots=True)
class MicFrame:
    pcm: bytes                       # int16 mono @ input_sample_rate
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class VadEvent:
    kind: Literal["speech_start", "speech_end"]
    prob: float = 1.0
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class TranscriptPartial:
    text: str
    words: list[dict] = field(default_factory=list)
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class TranscriptFinal:
    text: str
    words: list[dict] = field(default_factory=list)
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class TurnEndPredicted:
    confidence: float
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class GateDecision:
    addressed_to_me: float
    action: Literal["respond", "backchannel", "continue_listening", "ignore"]
    reason: str = ""
    urgency: Literal["now", "after_current_speaker", "none"] = "none"
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class SpeechChunk:
    text: str                        # clause to speak
    turn_id: int = 0
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class BargeIn:
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class GazeEvent:
    kind: Literal["gaze_on_robot", "gaze_off", "person_present", "person_left"]
    person: str = "unknown"
    conf: float = 1.0
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class PlaybackEvent:
    kind: Literal["started", "stopped", "finished"]
    words_spoken: str = ""           # words actually played (for truncation marker)
    ts: int = field(default_factory=_now)


@dataclass(slots=True)
class FloorState:
    state: str
    ts: int = field(default_factory=_now)
