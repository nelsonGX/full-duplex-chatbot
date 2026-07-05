"""Standalone VAP sanity check — no mic/ASR/floor, just the model on WAV(s).

    uv run python tests/vap_probe.py                    # app-realistic: 1 speaker, silent listener
    uv run python tests/vap_probe.py a_16k.wav          # your clip as the user; listener silent
    uv run python tests/vap_probe.py a_16k.wav b_16k.wav  # true 2-party (ch0=a, ch1=b)

Streams the clip(s) through VAP and reports p_shift = P(the listener/ch1 takes
the floor). Prints summary stats and every point where it crosses the threshold
(where src/vap.py would emit T.TURN_END). The 1-arg case matches what the app
actually feeds (ch1 silent); the 2-arg case shows the model on real dialogue.
"""
from __future__ import annotations

import sys
import wave

import numpy as np

sys.path.insert(0, ".")
from src.config import settings
from src.vap import _VapModel, turn_shift_edge

SAMPLES = "VAP-Realtime/input/wav_sample"
args = sys.argv[1:]
WAV0 = args[0] if args else f"{SAMPLES}/eng_mikey_16k.wav"
WAV1 = args[1] if len(args) > 1 else None


def load(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, f"{path}: need 16 kHz mono"
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return a


def main() -> None:
    model = _VapModel()
    if not model.ok:
        print("VAP model failed to load — check the clone/paths (see logs). Aborting.")
        return

    a0 = load(WAV0)
    a1 = load(WAV1) if WAV1 else np.zeros_like(a0)
    n = min(len(a0), len(a1))
    a0, a1 = a0[:n], a1[:n]

    step = 16000 // settings.vap_frame_rate
    win = model.win
    ch0 = np.zeros(win, dtype=np.float32)
    ch1 = np.zeros(win, dtype=np.float32)
    thr = settings.vap_shift_threshold
    latched = False

    ps = []
    fires = []
    for i in range(0, n - step, step):
        ch0 = np.concatenate([ch0[step:], a0[i:i + step]])
        ch1 = np.concatenate([ch1[step:], a1[i:i + step]])
        p_shift, _ = model.predict(ch0, ch1)
        ps.append(p_shift)
        emit, latched = turn_shift_edge(p_shift, thr, latched)
        if emit:
            fires.append((i + step) / 16000)

    ps = np.array(ps)
    listener = "silent (app scenario)" if WAV1 is None else WAV1
    print(f"\nch0 (speaker) = {WAV0}")
    print(f"ch1 (listener) = {listener}")
    print(f"duration {n/16000:.1f}s   threshold {thr}\n")
    print(f"p_shift:  min {ps.min():.3f}   mean {ps.mean():.3f}   max {ps.max():.3f}")
    print(f"frames over threshold: {(ps >= thr).sum()} / {len(ps)}")
    print(f"turn-end fires: {len(fires)}" + (f"  at t(s)= {[round(t,1) for t in fires[:20]]}" if fires else ""))
    if WAV1 is None and ps.max() < thr:
        print("\nNote: with a silent listener the model stays below threshold here — expected for a\n"
              "monologue with no clear yields. Lower VAP_SHIFT_THRESHOLD, or test with real\n"
              "start/stop speech (a short clip where you ask a question and stop).")


if __name__ == "__main__":
    main()
