"""Wiring + CLI/TUI. `uv run python -m src.main` (mic) or `--wav file.wav --script "a|b"`.

Degrades gracefully: no ANTHROPIC key -> canned cognition; no CARTESIA key ->
edge-tts; ENABLE_VISION=0 -> no webcam; no mic libs -> use --wav.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import statistics
import time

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


_FLOOR_COLORS = {
    "IDLE": "dim", "LISTENING": "cyan", "THINKING": "yellow",
    "SPEAKING": "green", "YIELDING": "magenta",
}
_ACTION_COLORS = {
    "respond": "green", "backchannel": "cyan",
    "continue_listening": "yellow", "ignore": "dim red",
}


async def _tui(bus: EventBus) -> None:
    try:
        from collections import deque
        from rich.layout import Layout
        from rich.live import Live
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
    except Exception:
        return

    s = {
        "floor": "IDLE", "vad": "silent",
        "partial": "", "final": "",
        "speaking": "", "playback": "idle", "turn_id": None,
        "gate": None, "turn_conf": None,
        "gaze": "—", "person": "—",
    }
    log_lines: deque = deque(maxlen=12)
    t0 = time.perf_counter()

    def clock() -> str:
        return f"{time.perf_counter() - t0:6.1f}s"

    def note(tag: str, msg: str, color: str = "white") -> None:
        log_lines.append(f"[dim]{clock()}[/] [{color}]{tag:<9}[/] {msg}")

    def bar(val: float, width: int = 12, color: str = "cyan") -> str:
        n = max(0, min(width, round(val * width)))
        return f"[{color}]{'█' * n}[/][dim]{'░' * (width - n)}[/]"

    def panel_state() -> Panel:
        t = Table.grid(padding=(0, 1))
        fc = _FLOOR_COLORS.get(s["floor"], "white")
        t.add_row("floor", f"[bold {fc}]{s['floor']}[/]")
        vad_c = "green" if s["vad"] == "speaking" else "dim"
        t.add_row("mic vad", f"[{vad_c}]{s['vad']}[/]")
        t.add_row("audio out", s["playback"])
        if s["turn_conf"] is not None:
            t.add_row("turn-end", f"{bar(s['turn_conf'])} {s['turn_conf']:.2f}")
        t.add_row("person", s["person"])
        t.add_row("gaze", s["gaze"])
        return Panel(t, title="state", border_style="cyan")

    def panel_convo() -> Panel:
        t = Table.grid(padding=(0, 1))
        t.add_column(justify="right", style="bold dim")
        t.add_column(overflow="fold")
        t.add_row("heard", s["final"] or "[dim]—[/]")
        t.add_row("hearing", f"[cyan]{s['partial']}[/]" if s["partial"] else "[dim]…[/]")
        speak = s["speaking"]
        t.add_row(f"{settings.robot_name}", f"[green]{speak}[/]" if speak else "[dim]—[/]")
        return Panel(t, title="conversation", border_style="green")

    def panel_gate() -> Panel:
        g = s["gate"]
        if not g:
            return Panel("[dim]no decision yet[/]", title="gate", border_style="magenta")
        t = Table.grid(padding=(0, 1))
        ac = _ACTION_COLORS.get(g.action, "white")
        t.add_row("addressed", f"{bar(g.addressed_to_me, color='magenta')} {g.addressed_to_me:.2f}")
        t.add_row("action", f"[bold {ac}]{g.action}[/]")
        t.add_row("urgency", g.urgency)
        t.add_row("reason", f"[dim]{g.reason}[/]")
        return Panel(t, title="gate", border_style="magenta")

    def panel_metrics() -> Panel:
        v = metrics.voice_to_voice_ms
        last = f"{v[-1]:.0f} ms" if v else "—"
        p50 = f"{statistics.median(v):.0f} ms" if v else "—"
        t = Table.grid(padding=(0, 1))
        t.add_row("v2v last", last)
        t.add_row("v2v p50", f"{p50}  [dim]({len(v)} turns)[/]")
        t.add_row("spec hit", f"{metrics.hit_rate*100:.0f}%  [dim]{metrics.speculation_hits}/{metrics.speculation_misses}[/]")
        t.add_row("barge-ins", str(metrics.barge_ins))
        t.add_row("ignored", str(metrics.ignored_turns))
        t.add_row("tokens", f"in {metrics.tokens_in} / out {metrics.tokens_out}")
        t.add_row("cost", f"[green]${metrics.cost_usd:.4f}[/]")
        return Panel(t, title="metrics", border_style="yellow")

    def panel_log() -> Panel:
        body = Text.from_markup("\n".join(log_lines) or "[dim]waiting for events…[/]")
        return Panel(body, title="events", border_style="blue")

    def render() -> Layout:
        root = Layout()
        root.split_column(
            Layout(name="top", size=9),
            Layout(panel_log(), name="log"),
        )
        root["top"].split_row(
            Layout(panel_state(), name="state"),
            Layout(name="mid"),
            Layout(panel_metrics(), name="metrics"),
        )
        root["top"]["mid"].split_column(
            Layout(panel_convo(), name="convo"),
            Layout(panel_gate(), name="gate"),
        )
        return Panel(root, title=f"[bold]{settings.robot_name}[/] — full-duplex", border_style="cyan")

    async def pump(topic, fn):
        async for ev in bus.subscribe(topic):
            fn(ev)

    def on_floor(ev):
        s["floor"] = getattr(ev, "state", str(ev))
        note("floor", s["floor"], _FLOOR_COLORS.get(s["floor"], "white"))

    def on_vad(ev):
        s["vad"] = "speaking" if ev.kind == "speech_start" else "silent"

    def on_partial(ev):
        s["partial"] = ev.text

    def on_final(ev):
        s["final"], s["partial"] = ev.text, ""
        note("heard", ev.text, "cyan")

    def on_turn(ev):
        s["turn_conf"] = ev.confidence

    def on_gate(ev):
        s["gate"] = ev
        note("gate", f"{ev.action} @ {ev.addressed_to_me:.2f} ({ev.reason})",
             _ACTION_COLORS.get(ev.action, "white"))

    def on_speak(ev):
        # accumulate clauses of the same turn into the full response message
        if ev.turn_id != s["turn_id"]:
            s["turn_id"], s["speaking"] = ev.turn_id, ""
        s["speaking"] = f"{s['speaking']} {ev.text}".strip()
        note("speak", ev.text, "green")

    def on_play(ev):
        s["playback"] = ev.kind  # full response stays visible; next turn resets it

    def on_barge(ev):
        note("barge-in", "user cut in — yielding floor", "red")

    def on_gaze(ev):
        if ev.kind in ("person_present", "person_left"):
            s["person"] = ev.person if ev.kind == "person_present" else "—"
        else:
            s["gaze"] = "on robot" if ev.kind == "gaze_on_robot" else "away"
        note("vision", f"{ev.kind} ({ev.person})", "blue")

    with Live(render(), refresh_per_second=12, transient=False) as live:
        async def refresh():
            while True:
                live.update(render())
                await asyncio.sleep(0.08)
        await asyncio.gather(
            pump(T.FLOOR_STATE, on_floor), pump(T.VAD, on_vad),
            pump(T.ASR_PARTIAL, on_partial), pump(T.ASR_FINAL, on_final),
            pump(T.TURN_END, on_turn), pump(T.GATE, on_gate),
            pump(T.SPEECH_CHUNK, on_speak), pump(T.PLAYBACK, on_play),
            pump(T.BARGE_IN, on_barge), pump(T.GAZE, on_gaze),
            refresh(),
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
    mic: Microphone | None = None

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
            if mic is not None:
                mic.stop()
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
