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
    """Normalize chat-completions and Responses usage objects."""

    if not isinstance(response, dict) or not isinstance(response.get("usage"), dict):
        return None
    raw = response["usage"]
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
