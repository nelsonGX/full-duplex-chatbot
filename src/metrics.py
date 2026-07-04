"""Latency + speculation instrumentation. Prints a report on exit."""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from .logging_setup import get_logger

log = get_logger("metrics")

# USD per 1M tokens: (input, output, cache_write_5m, cache_read). Keyed by model-id prefix.
# ponytail: hardcoded; update when Anthropic reprices. Falls back to Sonnet rates if unknown.
_PRICING = {
    "claude-sonnet": (3.0, 15.0, 3.75, 0.30),
    "claude-haiku": (1.0, 5.0, 1.25, 0.10),
    "claude-opus": (15.0, 75.0, 18.75, 1.50),
}


def _rates(model: str) -> tuple[float, float, float, float]:
    for prefix, r in _PRICING.items():
        if model.startswith(prefix):
            return r
    return _PRICING["claude-sonnet"]


@dataclass
class Metrics:
    voice_to_voice_ms: list[float] = field(default_factory=list)  # end of user speech -> first audio
    speculation_hits: int = 0
    speculation_misses: int = 0
    tokens_discarded: int = 0
    ignored_turns: int = 0
    barge_ins: int = 0

    # token accounting
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cache_read: int = 0
    tokens_cache_write: int = 0
    cost_usd: float = 0.0

    # transient markers keyed by name -> perf_counter_ns
    _marks: dict[str, int] = field(default_factory=dict)
    phase_ms: dict[str, list[float]] = field(default_factory=dict)

    def add_usage(self, model: str, usage) -> None:
        """Accumulate tokens + USD from an Anthropic `usage` object (or dict)."""
        if isinstance(usage, dict):
            g = lambda k: usage.get(k) or 0
        else:
            g = lambda k: getattr(usage, k, 0) or 0
        in_t = g("input_tokens")
        out_t = g("output_tokens")
        cw = g("cache_creation_input_tokens")
        cr = g("cache_read_input_tokens")
        ri, ro, rw, rr = _rates(model)
        cost = (in_t * ri + out_t * ro + cw * rw + cr * rr) / 1e6
        self.tokens_in += in_t
        self.tokens_out += out_t
        self.tokens_cache_write += cw
        self.tokens_cache_read += cr
        self.cost_usd += cost
        log.info("token_usage", model=model, in_t=in_t, out_t=out_t,
                 cache_w=cw, cache_r=cr, cost_usd=round(cost, 6), total_usd=round(self.cost_usd, 4))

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

    def record_phase(self, name: str, ms: float) -> None:
        self.phase_ms.setdefault(name, []).append(ms)
        log.info("latency_phase", phase=name, ms=round(ms, 1))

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
            f"tokens in/out:         {self.tokens_in} / {self.tokens_out}  (cache r/w {self.tokens_cache_read}/{self.tokens_cache_write})",
            f"est. cost:             ${self.cost_usd:.4f}",
        ]
        if self.phase_ms:
            lines.append("phase medians:")
            for name, values in sorted(self.phase_ms.items()):
                lines.append(f"  {name}: {statistics.median(values):.0f} ms")
        lines.append("===========================")
        out = "\n".join(lines)
        log.info("metrics_report", hit_rate=self.hit_rate, p50_ms=p50, turns=len(v))
        return out


metrics = Metrics()
