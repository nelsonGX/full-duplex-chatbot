# Full-Duplex Conversational Prototype

A continuously ticking **perception → decision loop** (not request/response): it listens
all the time, decides on every tick whether it's being addressed and whether to speak,
speculatively generates responses before you finish talking, and yields gracefully when
interrupted. Windows 11 / Python 3.11+ / asyncio. See `specs.md` and `context.md` for the
full design, `DECISIONS.md` for assumptions.

> **Headphones required (v1 has no acoustic echo cancellation).** `SELF_ECHO_GUARD=1`
> mutes the mic while the robot talks as a crude stand-in.

## Setup (uv)

```powershell
uv sync                      # core deps
copy .env.example .env       # fill in what you have (all keys optional)
```

Optional extras:

```powershell
uv sync --extra models       # Silero VAD + Smart Turn v3 (local decision models, CPU ok)
uv sync --extra vision       # OpenCV + MediaPipe gaze/presence
uv sync --extra cartesia     # Cartesia Sonic streaming TTS
uv sync --extra dev          # pytest
```

**PortAudio (sounddevice):** the `sounddevice` wheel bundles PortAudio on Windows — no
separate install. If mic/speaker init fails, it falls back through WASAPI → MME; you can
always run mic-free with `--wav`.

**PyTorch (only for `--extra models`):** default is CPU. For CUDA (optional, speeds up
Smart Turn):

```powershell
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Run

```powershell
uv run python -m src.main                    # live mic + speaker (needs ASR key)
uv run python -m src.main --wav clip.wav --script "robot what time is it"   # no mic/ASR key
uv run python -m src.main --no-tui           # plain logs
```

`--wav` must be 16 kHz mono. `--script` supplies the transcript for each speech segment
(pairs with the `ScriptedASR` fake so you can drive the whole loop deterministically).
A latency + speculation report prints on exit; structured logs land in `logs/session.jsonl`.

## What runs where

| Path | On device (fast) | Cloud |
|---|---|---|
| VAD | Silero (or energy fallback) | — |
| Turn end | Smart Turn v3 (or silence baseline) | — |
| Addressee gate | — | Claude Haiku (heuristic fallback) |
| Cognition | — | Claude Sonnet, streaming + prompt caching |
| ASR | — | AssemblyAI (or ScriptedASR) |
| TTS | edge-tts fallback | Cartesia Sonic |

## Tests

```powershell
uv run --extra dev pytest -q
```

Covers the materiality filter, floor state transitions, gate JSON validation, truncation
marker injection, and a WAV-driven end-to-end loop (`FakeAudioSource` → response / ignore),
all offline.

## Module map

`bus` events · `audio_io` duplex + FakeAudioSource · `vad` Silero · `asr` AssemblyAI/Scripted
· `turn` Smart Turn v3 · `gate` Haiku addressee filter · `cognition` speculative Claude
· `floor` state machine (barge-in, backchannel, ignore) · `tts` Cartesia/edge · `vision`
gaze deltas · `context` cached-prefix assembly · `metrics` · `main` wiring + TUI.
