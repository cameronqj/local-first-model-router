"""Sanitized route audit records."""

from __future__ import annotations

import json
import logging
import secrets
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .metrics import TokenUsage


def new_trace_id() -> str:
    return f"route-{secrets.token_hex(8)}"


def configure_logging(level: str = "INFO") -> None:
    """Configure sanitized process logging without touching request content."""

    logger = logging.getLogger("local_first_model_router")
    logger.setLevel(level.upper())
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)


class RouteAudit(BaseModel):
    """The safe, intentionally small route record exposed to callers."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(pattern=r"^route-")
    route_risk: str = "unknown"
    intent: str
    complexity: str
    confidence: float
    selected_tier: str
    selected_model: str
    reason_code: str
    fallback_used: bool
    tool_authority: str = "none"
    classifier_fingerprint: str = "unknown"


class RouteUsage(BaseModel):
    """Redacted provider usage associated with one route trace."""

    model_config = ConfigDict(extra="forbid")

    event_type: str = "route_usage"
    trace_id: str = Field(pattern=r"^route-")
    selected_tier: str
    selected_model: str
    usage: Optional[TokenUsage] = None
    accounting_status: Literal["reported", "unreported"] = "unreported"
    cost_status: Literal["not_inferred"] = "not_inferred"
    latency_ms: Optional[float] = Field(default=None, ge=0)
    ttft_ms: Optional[float] = Field(default=None, ge=0)
    completion_status: Literal["completed", "provider_error"] = "completed"
    error_type: Optional[str] = None
    error_status_code: Optional[int] = Field(default=None, ge=100, le=599)
    error_operation: Optional[str] = None
    error_detail: Optional[str] = None
    request_shape: Optional[dict[str, Any]] = None
    streamed: bool = False


class RouteRejection(BaseModel):
    """Sanitized explanation for a request that could not be routed safely."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(pattern=r"^route-")
    reason_code: str
    details: dict[str, Any] = Field(default_factory=dict)


class AuditRecorder:
    """Keep sanitized events in memory; raw request bodies are never stored."""

    def __init__(self, *, debug: bool = False, log_path: Optional[str] = None) -> None:
        self.debug = debug
        self.log_path = log_path
        self.logger = logging.getLogger("local_first_model_router.audit")
        self.events: list[RouteAudit] = []
        self.rejections: list[RouteRejection] = []
        self.usage_events: list[RouteUsage] = []

    def record(self, event: RouteAudit) -> RouteAudit:
        self.events.append(event)
        rendered = json.dumps(event.model_dump(), sort_keys=True)
        self.logger.info("route_decision %s", rendered)
        if self.log_path:
            path = Path(self.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(rendered + "\n")
        if self.debug:
            self.logger.debug("route_audit_event_recorded trace_id=%s reason_code=%s", event.trace_id, event.reason_code)
        return event

    def record_rejection(self, event: RouteRejection) -> RouteRejection:
        self.rejections.append(event)
        rendered = json.dumps({"event_type": "route_rejected", **event.model_dump()}, sort_keys=True)
        self.logger.warning("route_rejected %s", rendered)
        if self.log_path:
            path = Path(self.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(rendered + "\n")
        return event

    def record_usage(self, event: RouteUsage) -> RouteUsage:
        self.usage_events.append(event)
        rendered = json.dumps(event.model_dump(), sort_keys=True)
        self.logger.info("route_usage %s", rendered)
        if self.log_path:
            path = Path(self.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(rendered + "\n")
        return event

    def diagnostics(self) -> dict[str, Any]:
        return {
            "events": [event.model_dump() for event in self.events],
            "rejections": [event.model_dump() for event in self.rejections],
            "usage_events": [event.model_dump() for event in self.usage_events],
            "debug": self.debug,
        }

    def last(self) -> Optional[RouteAudit]:
        return self.events[-1] if self.events else None


def contains_sensitive_value(value: Any, forbidden: Iterable[str]) -> bool:
    """Test helper used by redaction tests without serializing request bodies."""

    rendered = repr(value)
    return any(secret and secret in rendered for secret in forbidden)
