# AGENT BUILD PROMPT — Full-Duplex Conversational Prototype (Windows / Python)

You are building a **desktop prototype of a full-duplex, human-like conversational AI system** on **Windows 11 with Python 3.11+**. This is the conversation core of a future humanoid robot. There is no robot hardware yet: input is the default microphone, output is the default speaker, and an optional webcam provides gaze/presence signals. The user will wear **headphones** during testing (no acoustic echo cancellation in v1 — document this assumption).

The defining requirement: the system is NOT a request/response chatbot. It is a **continuously ticking perception→decision loop** that listens all the time, decides on every tick whether it is being addressed and whether to speak, speculatively generates responses before the user finishes talking, and yields gracefully when interrupted. Token waste is acceptable; latency and naturalness are not negotiable.

---

## 1. Tech stack (fixed — do not substitute without noting why)

- **Python 3.11+**, `asyncio` throughout. On Windows, set `asyncio.WindowsSelectorEventLoopPolicy()` if any library requires it; otherwise default Proactor loop is fine. Test this early.
- **Audio I/O:** `sounddevice` (PortAudio) for full-duplex mic capture + speaker playback at 16 kHz mono input / 24 kHz output. Do NOT use PyAudio.
- **VAD:** Silero VAD via `onnxruntime` (CPU is fine).
- **Turn detection:** **Smart Turn v3** from `pipecat-ai/smart-turn` (Hugging Face `pipecat-ai/smart-turn-v3`). Run locally with PyTorch or ONNX. It takes raw audio and outputs a probability the speaker has finished. If GPU is present use CUDA, else CPU — measure and log inference time.
- **ASR:** AssemblyAI Universal-Streaming realtime WebSocket API (`ASSEMBLYAI_API_KEY` env var). Must consume **word-level partials**. Abstract behind an `ASRProvider` interface so Deepgram can be swapped in.
- **Cognition LLM:** Anthropic API, `claude-sonnet-4-6`, **streaming**, with **prompt caching** (`cache_control` on the stable system/persona prefix). `ANTHROPIC_API_KEY` env var.
- **Gating LLM:** Anthropic API, `claude-haiku-4-5`, non-streaming, strict-JSON output.
- **TTS:** Cartesia Sonic (streaming WebSocket, `CARTESIA_API_KEY`), abstracted behind `TTSProvider`. Fallback provider: `edge-tts` (free, non-streaming — acceptable degraded mode) so the system runs without a Cartesia key.
- **Event bus:** in-process `asyncio`-based pub/sub (a small `EventBus` class with topic subscriptions). Do NOT require NATS in v1, but design the `EventBus` interface so a NATS backend can replace it later without touching subscribers.
- **Optional vision (feature-flagged, `ENABLE_VISION=1`):** OpenCV + MediaPipe face landmark/head-pose at ~10 Hz from webcam → emit `gaze_on_robot` / `gaze_off` / `person_present` delta events only.
- **Config:** `pydantic-settings` reading `.env`. **Logging:** `structlog`, JSON lines to `logs/`, with per-event monotonic timestamps (`time.perf_counter_ns`).

## 2. Architecture — modules to implement

```
src/
  bus.py            # EventBus: publish(topic, event), subscribe(topic) -> async iterator
  events.py         # typed dataclasses: TranscriptPartial, TranscriptFinal, VadEvent,
                    #   TurnEndPredicted, GateDecision, SpeechChunk, BargeIn, GazeEvent...
  audio_io.py       # duplex audio: mic frames -> bus; playback queue <- TTS, cancellable
  vad.py            # Silero wrapper -> speech_start/speech_end events
  asr.py            # ASRProvider ABC + AssemblyAI impl -> partial/final transcript events
  turn.py           # Smart Turn v3 wrapper; runs on VAD-segmented audio;
                    #   emits TurnEndPredicted{confidence}
  gate.py           # gating loop: on material events, call Haiku with rolling event window,
                    #   emit GateDecision{addressed_to_me, action, urgency}
  cognition.py      # speculative generator (see §3) using Claude streaming + prompt caching
  floor.py          # floor-control state machine (see §4)
  tts.py            # TTSProvider ABC + Cartesia streaming impl + edge-tts fallback;
                    #   clause-level chunking; mid-stream cancel; reports words spoken
  vision.py         # optional webcam gaze/presence deltas
  context.py        # conversation state: per-turn history, truncation markers,
                    #   cached-prefix assembly
  metrics.py        # latency + speculation-hit-rate instrumentation
  main.py           # wiring + CLI (rich-based TUI showing state, partials, decisions)
tests/
```

## 3. Speculative generation (core mechanic — implement exactly)

1. While the user is speaking, on each **materially new** ASR partial AND `GateDecision.action in {respond}` (or high `addressed_to_me`), start a streaming Claude request treating the partial as the provisional user turn. Cancel any previous in-flight speculation first (max 1 concurrent).
2. **Materiality filter:** ignore partial updates that only append fillers/stopwords or change <2 content tokens; debounce 150 ms.
3. Buffer streamed output tokens; do NOT send to TTS yet.
4. When `TurnEndPredicted.confidence >= 0.6` AND VAD confirms silence: compare final transcript vs speculated transcript (normalized Levenshtein or token-set ratio via `rapidfuzz`). If similarity ≥ 0.9 → release buffer to TTS immediately (record a speculation HIT). Else cancel, regenerate from final transcript (record MISS; prefix cache makes this cheap).
5. Prompt structure: `[cached: system persona + behavior rules + tool schemas] + [cached: conversation history] + [uncached tail: recent perception events + current partial]`. Mark cache breakpoints with `cache_control: {"type": "ephemeral"}`.
6. Log per turn: speculation count, hit/miss, tokens discarded, effective latency (end-of-user-speech → first TTS audio sample).

## 4. Floor controller (explicit state machine)

States: `IDLE, LISTENING, PREPARING, SPEAKING, YIELDING`.
Rules:
- **Barge-in:** if VAD detects user speech ≥300 ms while `SPEAKING` → let TTS finish the current clause chunk (do not hard-cut mid-word), then cancel remaining queue, transition to `YIELDING`→`LISTENING`. Inject into history: `"[assistant was interrupted; user heard only: '<words actually played>']"` — compute from TTS word timing or chunk boundaries.
- **Backchannel in:** if user utterance during `SPEAKING` is <700 ms and matches a backchannel list ("mm", "yeah", "嗯", "喔", "ok") via quick ASR partial → do NOT yield; keep speaking.
- **Ignore:** if `GateDecision.addressed_to_me < 0.5` on a completed user turn → stay `LISTENING`, log the ignored turn. The TUI must visibly show "heard but not addressed to me".
- Robot yields on simultaneous starts (within 250 ms).

## 5. Gating model contract

Call Haiku with the last ~30 s of events (transcripts w/ tentative speaker, gaze events if enabled, who spoke last, whether robot was recently addressed) and require this exact JSON schema (validate with pydantic; retry once on invalid):
```json
{"addressed_to_me": 0.0, "action": "respond|backchannel|continue_listening|ignore", "reason": "short string"}
```
Bias conservative: instruct the model that false positives (butting in) are worse than false negatives. If no name mention, no gaze signal, and no recent robot turn → cap addressed_to_me at 0.6.

## 6. Non-negotiable acceptance criteria

1. `python -m src.main` runs on a clean Windows 11 machine after `pip install -r requirements.txt` + `.env` setup; degrades gracefully (edge-tts, no vision) when optional keys/hardware are absent.
2. End-of-user-speech → first audio out: **p50 ≤ 800 ms** on the cold path; on speculation hits, **≤ 250 ms**. Print a latency report on exit.
3. Barge-in works: interrupting mid-response stops speech within one clause and the next exchange proves the model knows where it was cut off.
4. Addressee filtering works: with the phrase "I'm talking to myself now" style tests, or two people conversing (simulate with a second audio source/recording), the system logs turns as ignored and stays silent; saying the robot's wake-name re-engages it.
5. No event-loop stalls: audio callback never blocks (audio thread → `asyncio` via thread-safe queue); all network I/O async.
6. Speculation hit rate ≥ 50% on ordinary sentences (report it).
7. `pytest` unit tests for: materiality filter, floor state transitions, gate JSON validation, truncation-marker injection. Integration test with a WAV-file-driven fake mic (`FakeAudioSource`) so the full loop is testable without a microphone.

## 7. Milestones (commit at each)

M1: audio I/O + VAD + streaming ASR printing partials live.
M2: Smart Turn v3 integrated; log turn-end predictions vs silence-timeout baseline.
M3: half-duplex loop (final transcript → Claude → streaming TTS) with clause chunking + barge-in.
M4: speculative generation + prompt caching + metrics.
M5: gating model + ignore behavior + TUI state display.
M6: optional vision gaze events fused into gate. Polish, README with setup for Windows (PortAudio wheel notes, CUDA optional).

## 8. Known Windows pitfalls (handle proactively)

- `sounddevice` duplex streams: use separate input/output streams if a combined duplex stream glitches with WASAPI; prefer WASAPI hostapi, fall back to MME.
- No AEC in v1: README must state headphones required; add a config `SELF_ECHO_GUARD=1` that suppresses VAD while TTS is playing minus a 200 ms tail, as a crude stand-in.
- Long-running WebSockets (ASR/TTS) must auto-reconnect with backoff; the loop must survive a dropped connection without crashing.
- PyTorch on Windows: pin versions in requirements; provide CPU-only install line and optional CUDA line.

Work autonomously: after each milestone run the system (or the WAV-driven integration test), inspect logs and latency numbers, and fix regressions before moving on. Ask no questions unless an API contract is genuinely ambiguous; prefer making a documented assumption in `DECISIONS.md`.