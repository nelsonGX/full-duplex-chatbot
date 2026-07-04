# Decisions & documented assumptions

- **No AEC in v1 (headphones required).** Spec §8. `SELF_ECHO_GUARD=1` suppresses
  VAD while TTS plays (+200 ms tail) as a crude stand-in. Real AEC/pVAD is future work.
- **Graceful degradation is a first-class path.** Missing keys/hardware never crash:
  - no `ANTHROPIC_API_KEY` → cognition returns a canned line, gate uses a local
    wake-name/continuation heuristic;
  - no `CARTESIA_API_KEY` → edge-tts (free);
  - no `ASSEMBLYAI_API_KEY` → use `--wav` + `--script` (ScriptedASR);
  - Silero/Smart-Turn not installed → energy-VAD and a silence-timeout turn baseline
    (both log which path they took).
- **Clause-level TTS, not mid-stream cancel.** The floor feeds one clause at a time and
  checks barge-in *between* clauses, so "finish the current clause" (spec §4) is free and
  we never need mid-word cancellation. Truncation marker uses clauses actually played.
- **"Words actually heard" is clause-granular**, not sample-exact. Player resolves a
  per-clause future when a chunk finishes; the marker lists completed clauses. Good enough
  without word-level TTS timestamps; upgrade to Cartesia word timings if needed.
- **Two-tier addressee decision.** A cheap local signal (`Gate.quick_addressed`) gates
  *speculation* during partials; the full Haiku gate makes the *speak/ignore* decision on
  the completed turn. Keeps Haiku off the per-partial hot path.
- **Speculation similarity** uses rapidfuzz `token_set_ratio` (falls back to stdlib
  `difflib` if absent). Threshold 0.9 (spec §3.4).
- **EventBus drops oldest on a full subscriber queue** rather than blocking producers —
  the audio hot path must never stall. Swap the class internals for NATS later; subscribers
  don't change.
- **Windows asyncio:** default Proactor loop is used (websockets + `to_thread` audio writes
  work fine); no SelectorEventLoop override was needed.
- **Metrics:** end-of-user-speech clock starts on `TurnEndPredicted`; v2v is measured at the
  first played clause. On the cold path this *includes* gate + LLM latency (expected);
  speculation hits collapse it toward the ~250 ms target.
