"""Latency aggregation for pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class LatencyStats:
    count: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def summarize_latencies(samples_ms: List[float]) -> LatencyStats:
    if not samples_ms:
        return LatencyStats()
    vals = sorted(float(x) for x in samples_ms)
    n = len(vals)
    return LatencyStats(
        count=n,
        mean_ms=sum(vals) / n,
        p50_ms=_percentile(vals, 0.50),
        p95_ms=_percentile(vals, 0.95),
        min_ms=vals[0],
        max_ms=vals[-1],
    )


def summarize_stage_latencies(
    rows: List[Dict[str, float]],
) -> Dict[str, LatencyStats]:
    """
    rows: list of dicts like {"embed_ms": 12.0, "vector_ms": 45.0, ...}
    """
    if not rows:
        return {}
    stages = set()
    for row in rows:
        stages.update(row.keys())
    out: Dict[str, LatencyStats] = {}
    for stage in sorted(stages):
        samples = [float(row[stage]) for row in rows if stage in row]
        out[stage] = summarize_latencies(samples)
    return out


@dataclass
class TimedStages:
    """Mutable timing collector for one retrieval/answer pass."""

    stages: Dict[str, float] = field(default_factory=dict)

    def set(self, name: str, seconds: float) -> None:
        self.stages[f"{name}_ms"] = round(seconds * 1000.0, 2)

    def to_dict(self) -> Dict[str, float]:
        return dict(self.stages)
