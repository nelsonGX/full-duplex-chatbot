# Full-Duplex Conversational System for a Humanoid Robot
### Architecture & Implementation Spec — July 2026

**Design goal:** A robot that behaves like a human participant in a room — always perceiving, deciding on every tick whether to speak, ignoring conversation not addressed to it, responding with near-zero perceived latency, and handling overlap/barge-in gracefully. Token cost is explicitly traded for latency and naturalness.

---

## 0. Latency Budget (the contract everything serves)

Human conversational gaps average ~200–300 ms. Target: **voice-to-voice ≤ 500 ms p50, ≤ 800 ms p95**, with speculation making the *effective* response latency near zero when predictions hit.

| Stage | Budget (p50) | Notes |
|---|---|---|
| Mic → ASR partial | 100–150 ms | streaming partials, word-level |
| Turn-end decision | 50–100 ms | semantic endpointing, local inference |
| LLM first token | ~0 ms effective | already mid-generation via speculation; cold path 300–500 ms |
| TTS first audio | 60–100 ms | streaming, sentence-chunked |
| Playback start | 20–40 ms | local audio path, no cloud round-trip for output buffer |

Rule: anything on the *decision path* (VAD, turn detection, gating) runs **on-device**. Only the big-brain LLM and deliberate vision may go to cloud.

---

## 1. System Topology

```
                    ┌─────────────────────────────────────────┐
                    │              EVENT BUS (NATS)            │
                    └──┬───────┬───────┬───────┬───────┬──────┘
   ┌──────────┐        │       │       │       │       │
   │ Mic array│──► ASR/diar ──►│       │       │       │
   │ (beamform│    (streaming) │       │       │       │
   └──────────┘                │       │       │       │
   ┌──────────┐                ▼       ▼       ▼       ▼
   │ Cameras  │──► Perception  Turn-  Gating  Cognition Motor/
   │ (RGB+D)  │    (VLM+CV)    taking (fast   (big LLM, Behavior
   └──────────┘    events      ctrl   LLM)    speculative) 
                               │       │       │       │
                               └───────┴───┬───┴───────┘
                                           ▼
                                    Floor Controller
                                    (state machine)
                                           ▼
                                  TTS (streaming) ──► Speaker
```

Everything is an event producer/consumer on a single bus. You already run NATS — use it (JetStream for replay/debugging, core NATS for the hot path). Every event is timestamped against a monotonic clock so components can reason about ordering and staleness.

---

## 2. Layer-by-Layer Specification

### 2.1 Audio Front-End (on-device)

- **Hardware:** 4–6 mic circular array on the head. Beamforming + AEC (acoustic echo cancellation) is *mandatory* — the robot must subtract its own voice or barge-in detection is impossible. Use Speex/WebRTC AEC or the DSP on an XMOS/ReSpeaker-class array.
- **Personalized VAD (pVAD):** Silero VAD as the base, but layer speaker-conditioned filtering on top — recent full-duplex systems (e.g. FireRedChat) use streaming personalized VAD to suppress background speakers and cut false barge-ins. In a room with multiple people this is the difference between usable and chaos.
- **Diarization + speaker ID:** streaming diarization with enrolled voiceprints for known people. Emit `speech_start{speaker=A}`, `speech_end{speaker=A}` events.

### 2.2 Streaming ASR

**Primary choice: Deepgram Flux or AssemblyAI Universal-Streaming.** Both give word-level partials at low latency. Note that Flux bundles its own turn detection which cannot be disabled — since you want application-level turn control (you do, see 2.3), either use it in a mode where you own the endpointing or pick AssemblyAI/Speechmatics, which expose partials cleanly and let pipeline code handle turns.

**On-device fallback:** NVIDIA Parakeet/Canary (NeMo) or faster-whisper on the robot's GPU, for offline operation and privacy-sensitive deployments. For a Mandarin/Taiwanese-Mandarin-heavy environment, benchmark FunASR Paraformer-streaming too — it's still strong for zh-TW and runs locally.

ASR output goes on the bus as `transcript_partial` / `transcript_final` events tagged with speaker ID.

### 2.3 Turn-Taking Controller (the most important 400 MB in the system)

Do **not** use silence-timeout endpointing. Use a dedicated semantic turn model on raw audio:

- **Smart Turn v3 (pipecat-ai):** open source (BSD-2), analyzes the waveform (prosody + semantics, not just transcript), ~65 ms inference, multilingual including **zh and ja**. This is the default pick.
- **Consider Easy Turn / TEN Turn Detection** if you need richer states: Easy Turn classifies *complete / incomplete / backchannel / wait* rather than a binary done/not-done — the backchannel class ("mm-hm" that shouldn't grab the floor) is directly useful for your floor controller.
- Fuse turn-model output with VAD and gaze (from vision): a person pausing *while looking at the robot expectantly* is a stronger end-of-turn signal than audio alone. This multimodal fusion is where a robot can actually beat phone-based voice agents.

Output events: `turn_end_predicted{speaker, confidence}`, `backchannel_detected`, `interruption_detected`.

### 2.4 Continuous Perception (vision as ambient events, never scheduled images)

Two tiers, as previously designed:

**Tier 1 — ambient (always on, local):**
- Face detection + gaze/head-pose estimation at 10–15 Hz (classical CV / lightweight nets — L2CS-Net-class gaze models run fine on Jetson).
- Person tracking, entry/exit, proximity.
- A small VLM (Moondream 2/3, SmolVLM2, or Florence-2-class) sampled at ~1 Hz for scene deltas and coarse affect ("speaker appears confused/impatient").
- **Emit deltas only**, as compact structured text events: `gaze{person=A, target=robot, conf=0.92}`, `person_entered{id=B}`, `affect{person=A, state=impatient}`. Never inject "still looking" at frame rate — it bloats context and murders your prefix cache.

**Tier 2 — deliberate (tool call):**
- `look(query)` grabs a fresh high-res frame → strong VLM (cloud Claude/GPT-class with vision, or local Qwen-VL) for reading text, counting, fine inspection. The robot verbally bridges ("let me take a look…") while it runs.

**Hardware:** Jetson AGX Orin is sufficient; Jetson Thor if budget allows and you want headroom to co-locate a local 7–8B gating model + VLM + ASR fallback on one box. You already have Go2/Jetson experience — same toolchain (TensorRT, DeepStream optional).

### 2.5 Gating Model — the Addressee Filter (fast, cheap, always ticking)

A small model runs on **every material event** (new partial, gaze change, turn-end prediction) at ~100–300 ms cadence, over a compact rolling context (last ~30 s of events + conversation tail). It answers one structured question:

```json
{
  "addressed_to_me": 0.87,
  "action": "respond | backchannel | interrupt | continue_listening | ignore",
  "urgency": "now | after_current_speaker | none"
}
```

**Model options (pick by deployment constraint):**
- **Cloud:** Claude Haiku 4.5 — fast enough at this cadence, strong pragmatics.
- **Local:** a fine-tuned Qwen3-4B / Llama-3.x-8B (or even a distilled classifier head on a speech encoder) on the Jetson. For pure addressee detection, a fine-tuned small model beats a prompted large one — collect real interaction logs and fine-tune early.

**Addressee signals to fuse (in rough priority):** direct name mention ("Hey <robot>") → gaze-at-robot during speech onset → second-person deixis + semantic relevance to robot capabilities → conversational continuation (robot spoke last, same speaker responds within ~3 s). Two humans facing each other talking = ignore, even if content overlaps robot's domain. **Bias the gate conservative:** a robot that occasionally misses being addressed is mildly annoying; one that butts into human conversations is creepy and will get unplugged.

### 2.6 Cognition Layer — Speculative Big Model

**Model:** Claude Sonnet-class (or equivalent frontier model) via streaming API. This is where your "don't care about token waste" budget goes.

**Speculative generation loop:**
1. On each *materially changed* ASR partial where gate says `respond` is likely, launch/refresh a streaming generation with the partial as the (provisional) user turn.
2. **Materiality heuristic:** re-speculate only when new content words arrive or the semantic frame changes (an intent-delta check by the gating model, or a cheap embedding-distance threshold). Fillers, restarts, and "um" must not trigger regens.
3. Buffer the speculative output; **do not send to TTS** until `turn_end_predicted` fires with confidence above threshold.
4. On turn end: if the final transcript ≈ the speculated transcript (normalized-token or embedding similarity), release the buffer to TTS instantly → effective 0 ms LLM latency. If it diverged, kill and regenerate — you still saved the prefill.
5. Expect to discard the majority of speculated tokens. That's the design working, not failing.

Note: LiveKit Agents 1.5 now ships **preemptive generation enabled by default** with adaptive interruption handling — validation that this pattern is production-mainstream. Even if you build custom, steal their release/rollback semantics.

**Prefix caching is load-bearing.** Structure the prompt so the stable part (system prompt, persona, tool schemas, conversation history) is a cached prefix and only the tail (recent events + current partial) changes. With Anthropic's prompt caching this makes 10–20 speculation restarts per turn economically and latency-wise fine. This is *the* reason images and high-frequency perception spam must never enter the main context.

**Unspoken reasoning during user speech (SHANKS pattern):** while the user is still mid-turn, the big model can already run silent chain-of-thought and even *launch tool calls* on the partial ("check the weather in—" → prefetch likely queries). Same idea as StreamRAG's parallel query prediction: retrieval/tools should be racing the user's sentence, not waiting for it.

### 2.7 Floor Controller (explicit state machine — the robot's "manners" live here)

States: `IDLE → LISTENING → PREPARING (speculating) → SPEAKING → OVERLAP → YIELDING → IDLE`, plus `BACKCHANNELING` as a non-floor-taking overlay.

Key transition policies:
- **Barge-in (user interrupts robot):** don't hard-cut audio. Detect via pVAD (primary speaker only — background chatter must not stop the robot). Finish the current *clause* (not sentence — clause boundary from the TTS chunker), duck volume ~200 ms, yield. Record exactly where output was cut and inject `speech_truncated_at: "..."` into context so the model knows what the user actually heard.
- **Backchannel out:** when gate says `backchannel` while user holds a long turn, emit short pre-synthesized tokens ("嗯", "mm-hm", a nod via the motor layer) *without* leaving LISTENING. Pre-cache these audio clips; never spend a TTS round-trip on them.
- **Backchannel in:** user's "uh-huh" while robot speaks (classified by Easy-Turn-style model) → keep speaking. This single distinction removes the most robotic-feeling failure mode of naive barge-in.
- **Overlap resolution:** if both start within ~250 ms, robot yields by default (subordinate persona) unless urgency=now (safety warnings etc.).
- **Silence policy:** if gate confidence is borderline, a human-like clarification behavior (turn head toward speaker, "hmm?") is better than either wrongly answering or stone silence. Use the body — you have one.

### 2.8 Speech Output

- **TTS: Cartesia Sonic-3** — sub-100 ms TTFB streaming, good multilingual coverage (verify current zh-TW quality against MiniMax/Fish Audio, which are strong for Mandarin; Inworld TTS-2 currently tops the realtime TTS arena and is worth a bake-off). Requirements regardless of vendor: streaming input (accepts LLM tokens as they arrive), mid-stream cancellation, word-level timestamps (needed to know where barge-in cut you off).
- **Sentence/clause chunking:** aggregate LLM tokens to clause boundaries before dispatching to TTS (Pipecat's `SentenceAggregator` is the reference pattern). Chunk small enough that cancellation is responsive, large enough for natural prosody.
- **Prosody control:** inject SSML-ish controls from the affect channel — if perception says listener is impatient, the cognition layer shortens *and* the TTS speeds up slightly.

### 2.9 Async Tool Execution

- Tools **never block the voice loop.** The responder emits a bridge phrase, the tool runs in parallel, a follow-up generation incorporates the result.
- Speculative tool prefetch from partials (2.6) for read-only tools. **Never speculatively execute side-effecting tools** (sending messages, moving the robot arm) — those require a confirmed end-of-turn and, for anything consequential, verbal confirmation.
- Tool results arrive as bus events like everything else; the gate decides whether interrupting the current activity to report the result is warranted (human behavior: "oh, by the way, that thing you asked—").

### 2.10 Memory & Context Management

- **Rolling context:** verbatim recent conversation (~last 5–10 min) + compressed summary of the session + retrieved long-term memory per person (recognized via voice/face ID).
- **Compression is an offline job**, never on the hot path: a background worker summarizes and rewrites the cached prefix between lulls, then atomically swaps it (accepting one cold prefill at a quiet moment rather than during a turn).
- Multi-party state: track *per-speaker* dialogue threads. Human A's question and human B's side comment are different threads; the gate and responder both need this structure.

---

## 3. Alternative Considered: Native Full-Duplex Speech Models

Natively full-duplex speech-to-speech models (Moshi at ~160–200 ms latency, Step-Audio R1.1 — currently top of Big Bench Audio at 97% with a dual-brain design separating reasoning from articulation, plus Nova 2 Sonic, VITA-Audio, SALMONN-Omni) are architecturally the "correct" end state: they model both audio streams simultaneously instead of taking turns at all.

**Why not yet, for your use case:**
1. Reasoning quality still trails frontier text LLMs, and your robot needs real tool use + planning.
2. Addressee filtering and multimodal (vision) fusion aren't expressible — they hear one channel, they don't see gaze.
3. Controllability (persona, safety, floor policy) is weak versus an orchestrated pipeline where every policy is your code.

Notably, all production voice agents today are still built on the orchestrated cascade. **Hedge:** keep your architecture model-agnostic at the cognition layer so a future full-duplex model with tool-calling can slot in behind the same bus/floor-controller. The turn-taking controller design explicitly allows any half-duplex core to be upgraded to full-duplex behavior — which is exactly the property you want to preserve.

---

## 4. Framework Decision

- **Pipecat (v1.0, BSD-2)** — recommended base. Cleanest mental model (frame processors), 60+ integrations, Smart Turn native, Whisker/Tail debugging tooling, OpenTelemetry, no lock-in. You'll be replacing/augmenting its turn logic and inserting your gating model as a custom processor — its architecture is built for exactly that.
- **LiveKit Agents (1.5.x)** — pick instead if WebRTC transport matters (remote presence, multi-device rooms) or you want their adaptive interruption + preemptive generation out of the box rather than building it.
- Either way, the **event bus + floor controller + gating model are yours** — no framework ships addressee filtering or robot-embodied multimodal fusion. The framework is plumbing for the audio path; your differentiation lives above it.

---

## 5. Failure Modes & Mitigations

| Failure | Mitigation |
|---|---|
| Robot answers a conversation between two humans | Conservative gate bias; require multimodal agreement (gaze OR name) for cold-start addressing; log & fine-tune on false positives |
| Robot interrupts mid-thought pauses | Semantic turn model, never silence timeout; fuse gaze; tune threshold per-speaker over time |
| Robot talks over its own echo | Hardware AEC + pVAD; self-voice fingerprint suppression |
| Speculation thrash (regen storm on disfluent speech) | Materiality gate on partials; cap concurrent speculations to 1; debounce 150 ms |
| Prefix cache invalidation → latency spikes | Strict context discipline (no scheduled images, delta-only events); background compaction |
| Cloud LLM outage / network loss | Local 7–8B fallback on Jetson with degraded persona; robot verbally acknowledges reduced capability |
| Barge-in leaves model believing it said things it didn't | Word-timestamped TTS + truncation marker injected into history |
| Multiple people talk at once | Diarized threads; floor controller addresses one, acknowledges other ("一下喔, B — A, you were saying?") — this is a *feature* moment if handled |

---

## 6. Evaluation

Don't hand-tune by vibes. Use the emerging benchmark stack:
- **Full-Duplex-Bench v1.5** (overlap handling) and **v3** (tool use under real-world disfluency) — these test exactly your hard cases.
- Internal metrics: voice-to-voice latency p50/p95, speculation hit rate (% of buffered responses released unchanged), false barge-in rate, addressee precision/recall (target the ballpark LiveKit reports for interruption handling: ~86% precision / 100% recall — for addressing, you want precision even higher), turn-yield latency on barge-in.
- Wizard-of-Oz sessions early: a human puppeteering the floor controller tells you what the *policy* should be before you train models to implement it.

---

## 7. Build Order (pragmatic path)

1. **Weeks 1–2:** Pipecat pipeline: streaming ASR → LLM → streaming TTS, Silero VAD, Smart Turn v3. Single speaker, no vision. Measure the latency budget end to end.
2. **Weeks 3–4:** Floor controller state machine + clause-level barge-in with truncation markers + pre-cached backchannels.
3. **Weeks 5–6:** Speculative generation with prefix caching + materiality gating. Instrument speculation hit rate.
4. **Weeks 7–9:** Perception Tier 1 on Jetson (gaze, diarization, person events) + gating model v0 (prompted Haiku) → addressee filtering. This is the moment it stops being a voice bot and starts being a robot.
5. **Weeks 10–12:** Tier 2 `look()` tool, async tools with prefetch, multi-party threading, affect channel.
6. **Ongoing:** collect logs → fine-tune local gating model; bake-off TTS vendors for zh-TW/ja; evaluate native full-duplex models quarterly as the swap-in future.

---

## 8. Bill of Materials (reference)

| Component | Choice | Fallback / alt |
|---|---|---|
| Framework | Pipecat 1.0 | LiveKit Agents 1.5 |
| Transport/bus | NATS (JetStream for replay) | Redis Streams |
| ASR | AssemblyAI Universal-Streaming / Deepgram | Parakeet or FunASR local |
| VAD | Silero + speaker-conditioned pVAD | — |
| Turn detection | Smart Turn v3 (local, ~65 ms) | Easy-Turn (4-state) |
| Gating LLM | Haiku 4.5 (cloud) → fine-tuned Qwen3-4B (local) | classifier head |
| Cognition LLM | Claude Sonnet-class, streaming + prompt caching | local 8B degraded mode |
| Ambient VLM | Moondream/SmolVLM2 @ ~1 Hz on Jetson | Florence-2 |
| Deliberate VLM | frontier multimodal via `look()` tool | Qwen-VL local |
| TTS | Cartesia Sonic-3 (bake-off vs Inworld TTS-2, MiniMax for zh) | Kokoro/VITS local |
| Compute (edge) | Jetson AGX Orin (Thor if co-locating local LLM) | — |
| Mic | 4–6 mic array w/ AEC + beamforming | — |