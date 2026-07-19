"""Deterministic policy settings and capability/privacy helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from .backends import BackendTier
from .classifier import RoutingDecision


@dataclass(frozen=True)
class RouterPolicy:
    """Policy is the authority; the classifier supplies only advisory signals."""

    allow_remote: bool = False
    allow_private_remote: bool = False
    confidence_threshold: float = 0.75
    fallback_tiers: dict[BackendTier, tuple[BackendTier, ...]] = field(
        default_factory=lambda: {
            "local": ("cheap_remote",),
            "cheap_remote": ("premium_remote",),
            "premium_remote": (),
        }
    )
    allow_premium_downgrade: bool = False

    def remote_allowed(self, sensitivity: str) -> bool:
        if not self.allow_remote:
            return False
        return sensitivity == "public" or self.allow_private_remote

    def tier_allowed(self, tier: BackendTier, sensitivity: str) -> bool:
        if tier == "local":
            return True
        return self.remote_allowed(sensitivity)


def required_capabilities_known(decision: RoutingDecision, capabilities: set[str]) -> bool:
    """Unknown capability is unsafe; only explicit supported fields satisfy it."""

    return set(decision.required_capabilities).issubset(capabilities)


def infer_sensitivity(messages: list[dict[str, object]], explicit: Optional[str] = None) -> Literal["public", "private", "confidential"]:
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
    return "public"
