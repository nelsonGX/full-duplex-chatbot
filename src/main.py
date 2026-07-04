"""Wiring + CLI/TUI. `uv run python -m src.main` (mic) or `--wav file.wav --script "a|b"`.

Degrades gracefully: no ANTHROPIC key -> canned cognition; no CARTESIA key ->
edge-tts; ENABLE_VISION=0 -> no webcam; no mic libs -> use --wav.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib

from .audio_io import FakeAudioSource, Microphone, Player
from .asr import AssemblyAIASR, ScriptedASR
from .bus import EventBus
from .config import settings
from .context import Context
from .events import GateDecision, T, TranscriptPartial
from .floor import Floor
from .gate import Gate
from .cognition import Speculator
from .logging_setup import get_logger
from .metrics import metrics
from .tts import make_tts
from .turn import TurnDetector
from .vad import Vad
from .vision import Vision

log = get_logger("main")


async def _tui(bus: EventBus) -> None:
    try:
        from rich.live import Live
        from rich.panel import Panel
        from rich.table import Table
    except Exception:
        return
    state = {"floor": "IDLE", "partial": "", "gate": "", "playback": ""}

    def render():
        t = Table.grid(padding=(0, 1))
        t.add_row("[bold]state[/]", state["floor"])
        t.add_row("[bold]hearing[/]", state["partial"])
        t.add_row("[bold]gate[/]", state["gate"])
        t.add_row("[bold]audio[/]", state["playback"])
        t.add_row("[bold]tokens[/]",
                  f"in {metrics.tokens_in} / out {metrics.tokens_out}  [green]${metrics.cost_usd:.4f}[/]")
        return Panel(t, title=f"{settings.robot_name} — full-duplex", border_style="cyan")

    async def pump(topic, fn):
        async for ev in bus.subscribe(topic):
            fn(ev)

    def set_floor(ev): state["floor"] = getattr(ev, "state", str(ev))
    def set_partial(ev): state["partial"] = ev.text
    def set_gate(ev): state["gate"] = f"addressed={ev.addressed_to_me:.2f} {ev.action} ({ev.reason})"
    def set_play(ev): state["playback"] = ev.kind

    with Live(render(), refresh_per_second=12, transient=False) as live:
        async def refresh():
            while True:
                live.update(render())
                await asyncio.sleep(0.08)
        await asyncio.gather(
            pump(T.FLOOR_STATE, set_floor), pump(T.ASR_PARTIAL, set_partial),
            pump(T.GATE, set_gate), pump(T.PLAYBACK, set_play), refresh(),
        )


async def amain() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", help="drive from a WAV (16k mono) instead of the mic")
    ap.add_argument("--script", help="'utt1|utt2' transcripts paired with --wav speech segments")
    ap.add_argument("--no-tui", action="store_true")
    args = ap.parse_args()

    bus = EventBus()
    ctx = Context()
    player = Player(bus)
    tts = make_tts()
    gate = Gate(bus)
    spec = Speculator(ctx)
    floor = Floor(bus, ctx, gate, spec, tts, player)
    vad = Vad(bus)
    turn = TurnDetector(bus)
    vision = Vision(bus)

    tasks: list[asyncio.Task] = []

    print(f"[{settings.robot_name}] starting…  (logs -> logs/session.jsonl)")
    player_ok = await player.start()
    if not player_ok:
        print("  ! no audio output device — running muted (decisions still logged).")

    if args.wav:
        script = (args.script or "").split("|") if args.script else []
        tasks.append(asyncio.create_task(ScriptedASR(bus, script).run()))
        tasks.append(asyncio.create_task(FakeAudioSource(bus, args.wav).run()))
        print(f"  driving from WAV: {args.wav}")
    else:
        mic = Microphone(bus)
        if not await mic.start():
            print("  ! No microphone available.")
            print("    Run mic-free:  uv run python -m src.main --wav clip.wav --script \"hello robot\"")
            return
        if not settings.assemblyai_api_key:
            print("  ! ASSEMBLYAI_API_KEY not set — live speech won't be transcribed.")
            print("    Set it in .env, or test with --wav + --script.")
        tasks.append(asyncio.create_task(AssemblyAIASR(bus).run()))

    tasks.append(asyncio.create_task(vad.run()))
    tasks.append(asyncio.create_task(turn.run()))
    tasks.append(asyncio.create_task(gate.run()))
    tasks.append(asyncio.create_task(floor.run()))
    tasks.append(asyncio.create_task(vision.run()))
    if not args.no_tui:
        tasks.append(asyncio.create_task(_tui(bus)))
    else:
        print("  listening… (Ctrl+C to stop)")

    log.info("started", vision=settings.enable_vision, wav=bool(args.wav))
    try:
        await asyncio.gather(*tasks)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        for t in tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            player.stop()
        print("\n" + metrics.report())


def main() -> None:
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        print("\n" + metrics.report())
    except Exception:
        import traceback
        print("\n[fatal] the loop crashed:")
        traceback.print_exc()
        print("\nCheck logs/session.jsonl for the last events before the crash.")


if __name__ == "__main__":
    main()
