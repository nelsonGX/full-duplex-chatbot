"""Latency + speculation instrumentation. Prints a report on exit."""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from .logging_setup import get_logger

log = get_logger("metrics")


@dataclass
class Metrics:
    voice_to_voice_ms: list[float] = field(default_factory=list)  # end of user speech -> first audio
    speculation_hits: int = 0
    speculation_misses: int = 0
    tokens_discarded: int = 0
    ignored_turns: int = 0
    barge_ins: int = 0

    # transient markers keyed by name -> perf_counter_ns
    _marks: dict[str, int] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self._marks[name] = time.perf_counter_ns()

    def measure_from(self, name: str) -> float | None:
        start = self._marks.pop(name, None)
        if start is None:
            return None
        return (time.perf_counter_ns() - start) / 1e6

    def record_v2v(self, ms: float) -> None:
        self.voice_to_voice_ms.append(ms)
        log.info("v2v_latency", ms=round(ms, 1))

    def spec_hit(self) -> None:
        self.speculation_hits += 1

    def spec_miss(self, discarded_tokens: int = 0) -> None:
        self.speculation_misses += 1
        self.tokens_discarded += discarded_tokens

    @property
    def hit_rate(self) -> float:
        total = self.speculation_hits + self.speculation_misses
        return self.speculation_hits / total if total else 0.0

    def report(self) -> str:
        v = self.voice_to_voice_ms
        p50 = statistics.median(v) if v else float("nan")
        p95 = statistics.quantiles(v, n=20)[-1] if len(v) >= 20 else (max(v) if v else float("nan"))
        lines = [
            "===== SESSION METRICS =====",
            f"turns measured:        {len(v)}",
            f"voice->voice p50:      {p50:.0f} ms",
            f"voice->voice p95:      {p95:.0f} ms",
            f"speculation hit rate:  {self.hit_rate*100:.0f}%  ({self.speculation_hits} hit / {self.speculation_misses} miss)",
            f"tokens discarded:      {self.tokens_discarded}",
            f"barge-ins:             {self.barge_ins}",
            f"ignored (not addressed): {self.ignored_turns}",
            "===========================",
        ]
        out = "\n".join(lines)
        log.info("metrics_report", hit_rate=self.hit_rate, p50_ms=p50, turns=len(v))
        return out


metrics = Metrics()
