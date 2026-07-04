"""Full loop, WAV-driven fake mic, no network/hardware.

FakeAudioSource -> energy VAD -> silence-baseline turn -> ScriptedASR ->
heuristic gate (no key) -> Speculator (offline canned) -> Fake TTS/Player -> Floor.
Proves an addressed turn produces an assistant response and an unaddressed one is ignored.
"""
import asyncio
import struct
import tempfile
import wave
from pathlib import Path

from src.config import settings
# Force offline: heuristic gate + canned cognition, so this test is deterministic
# and needs no network (matches the "no network/hardware" contract above).
settings.anthropic_api_key = ""
settings.assemblyai_api_key = ""

from src.audio_io import FakeAudioSource
from src.bus import EventBus
from src.cognition import Speculator
from src.context import Context
from src.floor import Floor
from src.gate import Gate
from src.turn import TurnDetector
from src.vad import Vad
from src.asr import ScriptedASR


def _make_wav(path: str) -> None:
    sr = 16000
    samples = []
    lcg = 12345
    for _ in range(int(sr * 0.6)):  # 0.6 s of noise -> speech
        lcg = (1103515245 * lcg + 12345) & 0x7FFFFFFF
        samples.append((lcg % 12000) - 6000)
    samples += [0] * int(sr * 0.5)   # 0.5 s silence -> speech_end
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", s) for s in samples))


class FakeTTS:
    async def synth(self, text): return b"\x00\x00" * 240


class FakePlayer:
    async def start(self): pass
    async def play(self, pcm):
        fut = asyncio.get_running_loop().create_future(); fut.set_result(True); return fut
    async def cancel(self): pass
    def stop(self): pass


async def _run_turn(script, timeout=8.0):
    bus = EventBus()
    ctx = Context()
    gate = Gate(bus)
    spec = Speculator(ctx)
    floor = Floor(bus, ctx, gate, spec, FakeTTS(), FakePlayer())
    with tempfile.TemporaryDirectory() as d:
        wav = str(Path(d) / "u.wav")
        _make_wav(wav)
        tasks = [asyncio.create_task(c) for c in (
            Vad(bus).run(), TurnDetector(bus).run(), gate.run(), floor.run(),
            ScriptedASR(bus, script).run(), FakeAudioSource(bus, wav, realtime=False).run(),
        )]
        try:
            async def wait_assistant():
                while not any(t.role == "assistant" for t in ctx.history):
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(wait_assistant(), timeout)
        except asyncio.TimeoutError:
            pass
        for t in tasks:
            t.cancel()
        return ctx


def test_addressed_turn_gets_response():
    ctx = asyncio.run(_run_turn(["robot what time is it"]))
    assert any(t.role == "assistant" and t.text for t in ctx.history), \
        "addressed turn should produce an assistant response"


def test_unaddressed_turn_is_ignored():
    from src.metrics import metrics
    before = metrics.ignored_turns
    ctx = asyncio.run(_run_turn(["so anyway i told him it was fine"]))
    assert not any(t.role == "assistant" for t in ctx.history), \
        "conversation not addressed to the robot must be ignored"
    assert metrics.ignored_turns > before


if __name__ == "__main__":
    test_addressed_turn_gets_response()
    test_unaddressed_turn_is_ignored()
    print("integration ok")
