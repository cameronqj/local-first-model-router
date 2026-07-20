"""Measured transport metrics, deliberately separate from model quality metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class TokenUsage(BaseModel):
    """Provider-reported token counts; absent fields remain unknown."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)
    reasoning_tokens: Optional[int] = Field(default=None, ge=0)
    cache_read_tokens: Optional[int] = Field(default=None, ge=0)
    cache_write_tokens: Optional[int] = Field(default=None, ge=0)
    estimated_cost: Optional[float] = Field(default=None, ge=0)


def usage_from_response(response: Any) -> Optional[TokenUsage]:
    """Normalize provider-reported usage objects without estimating tokens."""

    if not isinstance(response, dict):
        return None
    raw = response.get("usage")
    if isinstance(raw, dict):
        input_tokens = raw.get("prompt_tokens", raw.get("input_tokens"))
        output_tokens = raw.get("completion_tokens", raw.get("output_tokens"))
        total_tokens = raw.get("total_tokens")
        output_details = raw.get("completion_tokens_details", raw.get("output_tokens_details", {}))
        input_details = raw.get("prompt_tokens_details", raw.get("input_tokens_details", {}))
        return TokenUsage(
            input_tokens=input_tokens if isinstance(input_tokens, int) else None,
            output_tokens=output_tokens if isinstance(output_tokens, int) else None,
            total_tokens=total_tokens if isinstance(total_tokens, int) else None,
            reasoning_tokens=(
                output_details.get("reasoning_tokens")
                if isinstance(output_details, dict) and isinstance(output_details.get("reasoning_tokens"), int)
                else None
            ),
            cache_read_tokens=(
                input_details.get("cached_tokens")
                if isinstance(input_details, dict) and isinstance(input_details.get("cached_tokens"), int)
                else None
            ),
        )
    normalized = response.get("normalizedUsage")
    if not isinstance(normalized, dict):
        return None
    input_tokens = normalized.get("inputTokens")
    output_tokens = normalized.get("outputTokens")
    reasoning_tokens = normalized.get("reasoningTokens")
    cache_read_tokens = normalized.get("cacheReadTokens")
    cache_writes = [normalized.get("cacheWrite5mTokens"), normalized.get("cacheWrite1hTokens")]
    cache_write_tokens = sum(value for value in cache_writes if isinstance(value, int))
    return TokenUsage(
        input_tokens=input_tokens if isinstance(input_tokens, int) else None,
        output_tokens=output_tokens if isinstance(output_tokens, int) else None,
        total_tokens=normalized.get("totalTokens") if isinstance(normalized.get("totalTokens"), int) else None,
        reasoning_tokens=reasoning_tokens if isinstance(reasoning_tokens, int) else None,
        cache_read_tokens=cache_read_tokens if isinstance(cache_read_tokens, int) else None,
        cache_write_tokens=cache_write_tokens or None,
    )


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
