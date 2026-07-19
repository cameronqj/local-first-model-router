"""Sanitized route audit records."""

from __future__ import annotations

import secrets
from collections.abc import Iterable
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


def new_trace_id() -> str:
    return f"route-{secrets.token_hex(8)}"


class RouteAudit(BaseModel):
    """The safe, intentionally small route record exposed to callers."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(pattern=r"^route-")
    intent: str
    complexity: str
    confidence: float
    selected_tier: str
    selected_model: str
    reason_code: str
    fallback_used: bool


class AuditRecorder:
    """Keep sanitized events in memory; raw request bodies are never stored."""

    def __init__(self, *, debug: bool = False) -> None:
        self.debug = debug
        self.events: list[RouteAudit] = []

    def record(self, event: RouteAudit) -> RouteAudit:
        self.events.append(event)
        return event

    def diagnostics(self) -> dict[str, Any]:
        return {"events": [event.model_dump() for event in self.events], "debug": self.debug}

    def last(self) -> Optional[RouteAudit]:
        return self.events[-1] if self.events else None


def contains_sensitive_value(value: Any, forbidden: Iterable[str]) -> bool:
    """Test helper used by redaction tests without serializing request bodies."""

    rendered = repr(value)
    return any(secret and secret in rendered for secret in forbidden)
