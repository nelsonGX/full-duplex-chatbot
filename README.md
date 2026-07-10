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

### VAP (continuous turn-taking, optional)

[Voice Activity Projection](https://arxiv.org/abs/2401.04868) predicts the user
*yielding the floor* continuously (~20 Hz), before the silence Smart Turn waits
for — so the robot takes its turn with more human-like timing. It's off by
default because it's a manual install (no pip package):

```powershell
git clone https://github.com/inokoj/VAP-Realtime   # into the repo root
uv pip install -e ./VAP-Realtime                    # package name: vap_realtime; CPU is fine
```

The pretrained weights ship in the clone under `VAP-Realtime/asset/`, which is
where the config defaults point — so with the clone in place you only need:

```
ENABLE_VAP=1
```

(The library's own loader tries to fetch weights from HuggingFace, whose repo
currently 404s; `src/vap.py` swaps in a local `torch.load` of `VAP_MODEL_PATH`.
Override `VAP_MODEL_PATH` / `VAP_CPC_PATH` / `VAP_LANGUAGE` if you moved the
clone or want the `jp`/`tri` checkpoints. `VAP_FRAME_RATE`/`VAP_CONTEXT_LEN_SEC`
must match the checkpoint filename.) Inference is ~28 ms/step on CPU, ~13 ms on
a CUDA GPU (50 ms budget at 20 Hz either way), run off the event loop via a
thread. `VAP_DEVICE` is `auto` (uses the GPU when present); force with
`cuda`/`cpu`. GPU needs a CUDA torch build — this repo pins one via
`[[tool.uv.index]] pytorch-cu128` in `pyproject.toml`; switch that to the `cpu`
index to revert. CPU already meets the realtime budget, so the GPU is optional.

VAP emits on the same `turn.end` topic as Smart Turn, so nothing else changes;
whichever fires first is used. **v1 covers turn-end during the user's turn**
(the robot listens silently → VAP's listener channel is genuinely silent).
VAP-driven *barge-in while the robot speaks* is deferred — it needs the robot's
own audio aligned with the echo-guarded mic (the AEC problem v1 punts on); the
300 ms VAD barge-in still handles that. If VAP or its weights are missing it
logs `vap_unavailable` and the Smart Turn path runs unchanged.

## Run

```powershell
uv run python -m src.main                    # live mic + speaker (needs ASR key)
uv run python -m src.main --wav clip.wav --script "robot what time is it"   # no mic/ASR key
uv run python -m src.main --no-tui           # plain logs
```

`--wav` must be 16 kHz mono. `--script` supplies the transcript for each speech segment
(pairs with the `ScriptedASR` fake so you can drive the whole loop deterministically).
A latency + speculation report prints on exit; structured logs land in `logs/session.jsonl`.

### OpenAI Realtime backend (experimental)

Set the following in `.env` to try native speech-to-speech generation:

```dotenv
OPENAI_API_KEY=your_api_key
ENABLE_OPENAI_REALTIME=1
OPENAI_REALTIME_MODEL=gpt-realtime-2.1
OPENAI_REALTIME_VOICE=marin
OPENAI_REALTIME_REASONING_EFFORT=low
```

This is intentionally a hybrid integration. Local VAD, Smart Turn/VAP, gaze,
the addressee gate, and the floor controller still decide when the robot may
speak. Realtime receives the microphone stream, but the app commits a turn and
sends `response.create` only after the gate approves it. Ignored turns clear the
remote input buffer. AssemblyAI is therefore still required for live partials
and final transcripts in this version.

Realtime output audio streams directly into the existing 24 kHz player. Tool
calls use the same local dispatcher as the cascade. Barge-in sends both
`response.cancel` and `conversation.item.truncate`; if the Realtime connection
or response fails before playback starts, the turn falls back to Claude plus
Cartesia/edge TTS. Disable the experiment with `ENABLE_OPENAI_REALTIME=0`.

## What runs where

| Path | On device (fast) | Cloud |
|---|---|---|
| VAD | Silero (or energy fallback) | — |
| Turn end | Smart Turn v3, or **VAP** continuous (or silence baseline) | — |
| Addressee gate | — | Claude Haiku (heuristic fallback) |
| Cognition | — | Claude Sonnet, streaming + prompt caching |
| ASR | — | AssemblyAI (or ScriptedASR) |
| TTS | edge-tts fallback | Cartesia Sonic |

With `ENABLE_OPENAI_REALTIME=1`, OpenAI Realtime replaces cognition and TTS for
approved turns; the other paths remain unchanged.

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
