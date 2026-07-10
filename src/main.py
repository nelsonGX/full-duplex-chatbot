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
from .realtime import OpenAIRealtime
from .tts import make_tts
from .turn import TurnDetector
from .vad import Vad
from .vap import VapDetector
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
        from rich import box
        from rich.align import Align
        from rich.columns import Columns
        from rich.console import Group
        from rich.layout import Layout
        from rich.live import Live
        from rich.markup import escape
        from rich.panel import Panel
        from rich.padding import Padding
        from rich.rule import Rule
        from rich.table import Table
        from rich.text import Text
    except Exception:
        return

    s = {
        "floor": "IDLE", "vad": "silent",
        "partial": "", "final": "",
        "speaking": "", "playback": "idle", "turn_id": None,
        "gate": None, "turn_conf": None,
        "gaze": "-", "person": "-",
    }
    log_lines: deque = deque(maxlen=10)
    transcript: deque = deque(maxlen=8)
    floor_path: deque = deque(maxlen=8)
    gate_history: deque = deque(maxlen=16)
    latency_history: deque = deque(maxlen=24)
    t0 = time.perf_counter()

    def clock() -> str:
        return f"{time.perf_counter() - t0:6.1f}s"

    def uptime() -> str:
        seconds = int(time.perf_counter() - t0)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def note(tag: str, msg: str, color: str = "white") -> None:
        safe = escape(str(msg))
        log_lines.append(f"[dim]{clock()}[/] [{color}]{tag:<9}[/] {safe}")

    def clip(text: str, limit: int = 180) -> str:
        text = " ".join(str(text).split())
        if len(text) <= limit:
            return text
        return f"{text[: limit - 3]}..."

    def bar(val: float, width: int = 12, color: str = "cyan") -> str:
        n = max(0, min(width, round(val * width)))
        full = "#" * n
        empty = "." * (width - n)
        return f"[{color}]{full}[/][dim]{empty}[/]"

    def spark(values: list[float], width: int = 24, color: str = "cyan") -> str:
        if not values:
            return "[dim]" + ("." * width) + "[/]"
        recent = list(values)[-width:]
        lo = min(recent)
        hi = max(recent)
        chars = "._:-=+*#"
        if hi <= lo:
            body = chars[0] * len(recent)
        else:
            body = "".join(chars[round((v - lo) / (hi - lo) * (len(chars) - 1))] for v in recent)
        return f"[{color}]{body.rjust(width, '.')}[/]"

    def pill(label: str, color: str, active: bool = True) -> str:
        style = f"bold {color}" if active else "dim"
        return f"[{style}] {escape(label)} [/]"

    def metric_card(label: str, value: str, detail: str = "", color: str = "cyan") -> Panel:
        body = Table.grid(padding=(0, 0))
        body.add_column()
        body.add_row(f"[dim]{label.upper()}[/]")
        body.add_row(f"[bold {color}]{value}[/]")
        if detail:
            body.add_row(f"[dim]{detail}[/]")
        return Panel(
            Padding(body, (0, 1)),
            box=box.ROUNDED,
            border_style=color,
            padding=(0, 0),
        )

    def panel_header() -> Panel:
        fc = _FLOOR_COLORS.get(s["floor"], "white")
        vad_active = s["vad"] == "speaking"
        playback_active = s["playback"] in {"started", "finished"}
        title = Text()
        title.append(settings.robot_name, style="bold cyan")
        title.append("  full-duplex cockpit", style="dim")

        status = Table.grid(expand=True)
        status.add_column(ratio=1)
        status.add_column(justify="right")
        status.add_row(
            title,
            "  ".join(
                [
                    pill(f"floor {s['floor']}", fc),
                    pill(f"mic {s['vad']}", "green" if vad_active else "white", vad_active),
                    pill(f"out {s['playback']}", "green" if playback_active else "white", playback_active),
                    f"[dim]up {uptime()}[/]",
                ]
            ),
        )
        return Panel(status, box=box.DOUBLE_EDGE, border_style=fc, padding=(0, 1))

    def panel_state() -> Panel:
        rows = Table.grid(padding=(0, 1))
        rows.add_column(justify="right", style="dim")
        rows.add_column()
        fc = _FLOOR_COLORS.get(s["floor"], "white")
        vad_c = "green" if s["vad"] == "speaking" else "dim"
        rows.add_row("floor", f"[bold {fc}]{s['floor']}[/]")
        rows.add_row("mic vad", f"[{vad_c}]{s['vad']}[/]")
        rows.add_row("audio out", escape(s["playback"]))
        if s["turn_conf"] is not None:
            rows.add_row("turn end", f"{bar(s['turn_conf'], width=16)} {s['turn_conf']:.2f}")
        rows.add_row("person", escape(s["person"]))
        rows.add_row("gaze", escape(s["gaze"]))

        activity = Text()
        for i, state in enumerate(floor_path):
            if i:
                activity.append(" > ", style="dim")
            activity.append(str(state), style=_FLOOR_COLORS.get(state, "white"))
        activity_panel = Panel(
            Align.left(activity or Text("waiting", style="dim")),
            title="floor path",
            border_style="dim",
            box=box.SIMPLE,
            padding=(0, 1),
        )
        return Panel(Group(rows, Rule(style="dim"), activity_panel), title="signals", border_style="cyan", box=box.ROUNDED)

    def panel_convo() -> Panel:
        live = Table.grid(padding=(0, 1), expand=True)
        live.add_column(justify="right", style="bold dim", width=11)
        live.add_column(ratio=1, overflow="fold")
        live.add_row("heard", escape(clip(s["final"])) if s["final"] else "[dim]-[/]")
        live.add_row("hearing", f"[cyan]{escape(clip(s['partial']))}[/]" if s["partial"] else "[dim]listening...[/]")
        speak = s["speaking"]
        live.add_row(settings.robot_name, f"[green]{escape(clip(speak, 260))}[/]" if speak else "[dim]-[/]")

        history = Table.grid(padding=(0, 1), expand=True)
        history.add_column(justify="right", style="bold dim", width=11)
        history.add_column(ratio=1, overflow="fold")
        for role, text, color in transcript:
            history.add_row(role, f"[{color}]{escape(clip(text, 120))}[/]")
        if not transcript:
            history.add_row("history", "[dim]no completed turns yet[/]")

        return Panel(
            Group(live, Rule("recent", style="dim"), history),
            title="conversation",
            border_style="green",
            box=box.ROUNDED,
        )

    def panel_gate() -> Panel:
        g = s["gate"]
        if not g:
            return Panel("[dim]no decision yet[/]", title="gate", border_style="magenta", box=box.ROUNDED)
        t = Table.grid(padding=(0, 1), expand=True)
        t.add_column(justify="right", style="dim")
        t.add_column(ratio=1)
        ac = _ACTION_COLORS.get(g.action, "white")
        t.add_row("addressed", f"{bar(g.addressed_to_me, width=18, color='magenta')} {g.addressed_to_me:.2f}")
        t.add_row("action", f"[bold {ac}]{g.action}[/]")
        t.add_row("urgency", escape(g.urgency))
        t.add_row("reason", f"[dim]{escape(clip(g.reason, 120))}[/]")

        strip = Text()
        for action, score in gate_history:
            color = _ACTION_COLORS.get(action, "white")
            strip.append("o", style=color if score >= 0.5 else f"dim {color}")
            strip.append(" ")
        history = Panel(strip or Text("no history", style="dim"), title="decisions", border_style="dim", box=box.SIMPLE)
        return Panel(Group(t, Rule(style="dim"), history), title="gate", border_style="magenta", box=box.ROUNDED)

    def panel_metrics() -> Panel:
        v = metrics.voice_to_voice_ms
        last = f"{v[-1]:.0f} ms" if v else "-"
        p50 = f"{statistics.median(v):.0f} ms" if v else "-"
        cards = Columns(
            [
                metric_card("v2v last", last, f"p50 {p50}", "yellow"),
                metric_card("spec hit", f"{metrics.hit_rate*100:.0f}%", f"{metrics.speculation_hits} hit / {metrics.speculation_misses} miss", "green"),
            ],
            expand=True,
            equal=True,
        )
        t = Table.grid(padding=(0, 1), expand=True)
        t.add_column(justify="right", style="dim")
        t.add_column(ratio=1)
        t.add_row("latency", spark(latency_history, color="yellow"))
        t.add_row("barge-ins", str(metrics.barge_ins))
        t.add_row("ignored", str(metrics.ignored_turns))
        t.add_row("tokens", f"in {metrics.tokens_in} / out {metrics.tokens_out}")
        t.add_row("cache", f"r {metrics.tokens_cache_read} / w {metrics.tokens_cache_write}")
        t.add_row("cost", f"[green]${metrics.cost_usd:.4f}[/]")
        return Panel(Group(cards, Rule(style="dim"), t), title="metrics", border_style="yellow", box=box.ROUNDED)

    def panel_log() -> Panel:
        body = Text.from_markup("\n".join(log_lines) or "[dim]waiting for events...[/]")
        return Panel(body, title="event stream", border_style="blue", box=box.ROUNDED)

    def render() -> Layout:
        root = Layout()
        root.split_column(
            Layout(panel_header(), name="header", size=3),
            Layout(name="body", ratio=1),
            Layout(panel_log(), name="log", size=12),
        )
        root["body"].split_row(
            Layout(name="left", ratio=1, minimum_size=28),
            Layout(panel_convo(), name="convo", ratio=2, minimum_size=42),
            Layout(name="right", ratio=1, minimum_size=32),
        )
        root["body"]["left"].split_column(
            Layout(panel_state(), name="state", ratio=1),
            Layout(panel_gate(), name="gate"),
        )
        root["body"]["right"].split_column(
            Layout(panel_metrics(), name="metrics", ratio=2),
            Layout(
                Panel(
                    Align.center(
                        Text.from_markup(
                            f"[bold]person[/] {escape(s['person'])}\n"
                            f"[bold]gaze[/]   {escape(s['gaze'])}"
                        ),
                        vertical="middle",
                    ),
                    title="vision",
                    border_style="blue",
                    box=box.ROUNDED,
                ),
                name="vision",
                ratio=1,
            ),
        )
        return root

    async def pump(topic, fn):
        async for ev in bus.subscribe(topic):
            fn(ev)

    def on_floor(ev):
        s["floor"] = getattr(ev, "state", str(ev))
        floor_path.append(s["floor"])
        note("floor", s["floor"], _FLOOR_COLORS.get(s["floor"], "white"))

    def on_vad(ev):
        s["vad"] = "speaking" if ev.kind == "speech_start" else "silent"

    def on_partial(ev):
        s["partial"] = ev.text

    def on_final(ev):
        s["final"], s["partial"] = ev.text, ""
        transcript.append(("user", ev.text, "cyan"))
        note("heard", ev.text, "cyan")

    def on_turn(ev):
        s["turn_conf"] = ev.confidence

    def on_gate(ev):
        s["gate"] = ev
        gate_history.append((ev.action, ev.addressed_to_me))
        note("gate", f"{ev.action} @ {ev.addressed_to_me:.2f} ({ev.reason})",
             _ACTION_COLORS.get(ev.action, "white"))

    def on_speak(ev):
        # Accumulate clauses of the same turn into the full response message.
        if ev.turn_id != s["turn_id"]:
            if s["speaking"]:
                transcript.append((settings.robot_name, s["speaking"], "green"))
            s["turn_id"], s["speaking"] = ev.turn_id, ""
        s["speaking"] = f"{s['speaking']} {ev.text}".strip()
        note("speak", ev.text, "green")

    def on_play(ev):
        s["playback"] = ev.kind
        if ev.kind in {"stopped", "finished"} and s["speaking"]:
            transcript.append((settings.robot_name, s["speaking"], "green"))
            s["speaking"] = ""
        if metrics.voice_to_voice_ms:
            last = metrics.voice_to_voice_ms[-1]
            if not latency_history or latency_history[-1] != last:
                latency_history.append(last)

    def on_barge(ev):
        note("barge-in", "user cut in - yielding floor", "red")

    def on_gaze(ev):
        if ev.kind in ("person_present", "person_left"):
            s["person"] = ev.person if ev.kind == "person_present" else "-"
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
    realtime = (
        OpenAIRealtime(bus)
        if settings.enable_openai_realtime and settings.openai_api_key
        else None
    )
    floor = Floor(bus, ctx, gate, spec, tts, player, realtime=realtime)
    vad = Vad(bus)
    turn = TurnDetector(bus)
    vision = Vision(bus)

    tasks: list[asyncio.Task] = []
    mic: Microphone | None = None

    print(f"[{settings.robot_name}] starting…  (logs -> logs/session.jsonl)")
    player_ok = await player.start()
    if not player_ok:
        print("  ! no audio output device — running muted (decisions still logged).")

    if settings.enable_openai_realtime and not settings.openai_api_key:
        print('  ! ENABLE_OPENAI_REALTIME=1 but OPENAI_API_KEY is missing; using cascade.')
    if realtime is not None:
        tasks.append(asyncio.create_task(realtime.run()))
        if await realtime.wait_ready():
            print(f'  OpenAI Realtime ready: {settings.openai_realtime_model}')
        else:
            print('  ! OpenAI Realtime not ready; turns will fall back to the cascade.')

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
    if settings.enable_vap:
        tasks.append(asyncio.create_task(VapDetector(bus).run()))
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
        if realtime is not None:
            with contextlib.suppress(Exception):
                await realtime.close()
        for t in tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            if mic is not None:
                mic.stop()
        with contextlib.suppress(Exception):
            player.stop()
        with contextlib.suppress(Exception):
            close_tts = getattr(tts, "close", None)
            if close_tts is not None:
                await close_tts()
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
