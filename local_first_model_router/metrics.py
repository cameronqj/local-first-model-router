"""Measured transport metrics, deliberately separate from model quality metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PerformanceSample:
    time_to_first_token_ms: Optional[float]
    tokens_per_second: Optional[float]
    latency_ms: float
    output_tokens: Optional[int] = None


def sample_from_timings(
    *, latency_ms: float, time_to_first_token_ms: Optional[float] = None, output_tokens: Optional[int] = None
) -> PerformanceSample:
    throughput = None
    if output_tokens is not None and latency_ms > 0:
        throughput = output_tokens / (latency_ms / 1000)
    return PerformanceSample(time_to_first_token_ms, throughput, latency_ms, output_tokens)
