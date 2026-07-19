"""Capability and performance probes; a probe result is evidence, not a guarantee."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Optional

from .metrics import PerformanceSample, sample_from_timings


def measure_call(
    call: Callable[[], Any],
    *,
    clock: Callable[[], float] = time.perf_counter,
    output_tokens: Optional[int] = None,
) -> tuple[Any, PerformanceSample]:
    started = clock()
    result = call()
    elapsed_ms = max(0.0, (clock() - started) * 1000)
    return result, sample_from_timings(latency_ms=elapsed_ms, output_tokens=output_tokens)


def capability_probe_result(*, capability: str, supported: bool, evidence: str) -> dict[str, Any]:
    """Return explicit probe evidence instead of inferring capability from model names."""

    return {"capability": capability, "supported": supported, "evidence": evidence}
