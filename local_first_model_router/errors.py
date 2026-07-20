"""Stable error types for routing and provider boundaries."""

from __future__ import annotations

from typing import Optional


class RouterError(Exception):
    """Base class for expected router failures."""

    reason_code = "router_error"


class RoutingError(RouterError):
    """A request could not be assigned a safe backend."""

    reason_code = "routing_error"


class NoSafeBackendError(RoutingError):
    """No healthy, capable backend satisfies the policy."""

    reason_code = "no_safe_backend"

    def __init__(
        self,
        message: str,
        *,
        details: Optional[dict[str, object]] = None,
        reason_code: str = "no_safe_backend",
    ) -> None:
        super().__init__(message)
        self.details = details or {}
        self.reason_code = reason_code


class CapabilityError(RoutingError):
    """The requested capability is missing or unknown."""

    reason_code = "unknown_or_missing_capability"


class ClassificationError(RouterError):
    """The local advisory classifier failed or returned invalid output."""

    reason_code = "classifier_failure"


class SensitivityDetectorError(RouterError):
    """The configured optional sensitivity detector is unavailable."""

    reason_code = "sensitivity_detector_unavailable"


class ProviderError(RouterError):
    """An upstream backend failed after routing was complete."""

    reason_code = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        backend: str = "unknown",
        status_code: Optional[int] = None,
        operation: Optional[str] = None,
        response_detail: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.status_code = status_code
        self.operation = operation
        self.response_detail = response_detail
