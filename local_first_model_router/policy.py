"""Deterministic policy settings and capability/privacy helpers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal, Optional

from .backends import BackendTier
from .classifier import RoutingDecision

RoutingProfile = Literal["conservative", "aggressive_local", "forced_premium", "forced_local"]
ToolAuthority = Literal["none", "read_only", "write", "execute"]
UnknownSensitivityMode = Literal["public", "local_only"]
Sensitivity = Literal["public", "private", "confidential"]

_SENSITIVITY_RANK: dict[str, int] = {"public": 0, "private": 1, "confidential": 2}

_TOOL_AUTHORITY_RANK: dict[str, int] = {
    "none": 0,
    "read_only": 1,
    "write": 2,
    "execute": 3,
}


@dataclass(frozen=True)
class RouterPolicy:
    """Policy is the authority; the classifier supplies only advisory signals."""

    allow_remote: bool = False
    allow_private_remote: bool = False
    confidence_threshold: float = 0.75
    profile: RoutingProfile = "conservative"
    max_local_tool_authority: ToolAuthority = "none"
    trust_tool_authority_header: bool = False
    unknown_sensitivity_mode: UnknownSensitivityMode = "public"
    fallback_tiers: dict[BackendTier, tuple[BackendTier, ...]] = field(
        default_factory=lambda: {
            "local": ("cheap_remote",),
            "cheap_remote": ("premium_remote",),
            "premium_remote": (),
        }
    )
    allow_premium_downgrade: bool = False

    def __post_init__(self) -> None:
        if self.profile not in {"conservative", "aggressive_local", "forced_premium", "forced_local"}:
            raise ValueError(f"unknown routing profile: {self.profile}")
        if self.max_local_tool_authority not in _TOOL_AUTHORITY_RANK:
            raise ValueError(f"unknown local tool authority: {self.max_local_tool_authority}")
        if self.unknown_sensitivity_mode not in {"public", "local_only"}:
            raise ValueError(f"unknown sensitivity mode: {self.unknown_sensitivity_mode}")

    def remote_allowed(self, sensitivity: str) -> bool:
        if not self.allow_remote:
            return False
        return sensitivity == "public" or self.allow_private_remote

    def tier_allowed(self, tier: BackendTier, sensitivity: str) -> bool:
        if tier == "local":
            return True
        return self.remote_allowed(sensitivity)

    def local_tool_authority_allowed(self, requested: str) -> bool:
        """Capability does not grant authority; the request must be explicitly permitted."""

        if requested not in _TOOL_AUTHORITY_RANK or requested == "none":
            return False
        return _TOOL_AUTHORITY_RANK[requested] <= _TOOL_AUTHORITY_RANK[self.max_local_tool_authority]


def required_capabilities_known(decision: RoutingDecision, capabilities: set[str]) -> bool:
    """Unknown capability is unsafe; only explicit supported fields satisfy it."""

    return set(decision.required_capabilities).issubset(capabilities)


def infer_sensitivity(
    messages: list[dict[str, object]],
    explicit: Optional[str] = None,
    *,
    unknown_default: Literal["public", "private"] = "public",
) -> Literal["public", "private", "confidential"]:
    if explicit in {"public", "private", "confidential"}:
        return explicit  # type: ignore[return-value]
    # System instructions can contain words such as "private" or "secret"
    # without the user actually sending sensitive data.
    text = " ".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") in {"user", "tool"}
    ).lower()
    if any(marker in text for marker in ("secret", "password", "api key", "private key", "confidential")):
        return "confidential"
    # Do not classify filesystem paths such as `/private/tmp/...` as private
    # user data. Require an actual privacy phrase instead of a bare substring.
    if any(marker in text for marker in ("internal report", "internal data", "private data", "private report", "customer data")):
        return "private"
    return unknown_default


def max_sensitivity(a: str, b: str) -> Sensitivity:
    """Return the higher-precedence sensitivity; never used to downgrade."""

    return a if _SENSITIVITY_RANK.get(a, 0) >= _SENSITIVITY_RANK.get(b, 0) else b  # type: ignore[return-value]


class SessionSensitivityStore:
    """Bounded session-id -> highest-seen-sensitivity map.

    Per-request sensitivity inference reads only that request's own message
    text, so a multi-turn session that stated a privacy phrase once can drift
    to `public` on a later, keyword-less turn and egress remotely. This store
    lets the API layer pin a session to the strongest sensitivity it has ever
    seen so a later benign-looking turn cannot undo it. Only a session id and
    a `public`/`private`/`confidential` value are kept; message content is
    never stored, and the store never itself decides to downgrade a session.

    The map is bounded to `max_sessions` entries. The least recently touched
    session is evicted first once the bound is exceeded, so memory cannot
    grow without limit across a long-running process.
    """

    def __init__(self, max_sessions: int = 4096) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        self.max_sessions = max_sessions
        self._sensitivity: OrderedDict[str, str] = OrderedDict()

    def elevate(self, session_id: Optional[str], sensitivity: str) -> Sensitivity:
        """Record `sensitivity` for `session_id` and return the effective value.

        With no session id there is nothing to pin, so the request's own
        sensitivity is returned unchanged.
        """

        if not session_id:
            return sensitivity  # type: ignore[return-value]
        previous = self._sensitivity.get(session_id, "public")
        effective = max_sensitivity(previous, sensitivity)
        self._sensitivity[session_id] = effective
        self._sensitivity.move_to_end(session_id)
        while len(self._sensitivity) > self.max_sessions:
            self._sensitivity.popitem(last=False)
        return effective

    def __len__(self) -> int:
        return len(self._sensitivity)


def resolve_tool_authority(
    body_value: object,
    header_value: Optional[str],
    *,
    trust_header: bool,
) -> ToolAuthority:
    """Resolve request authority once: body, trusted header, then none."""

    if isinstance(body_value, str) and body_value in _TOOL_AUTHORITY_RANK:
        return body_value  # type: ignore[return-value]
    if trust_header and header_value in _TOOL_AUTHORITY_RANK:
        return header_value  # type: ignore[return-value]
    return "none"
