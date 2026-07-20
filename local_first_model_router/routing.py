"""Fast path, advisory classification, and deterministic backend selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from .audit import AuditRecorder, RouteAudit, RouteRejection, new_trace_id
from .backends import Backend, BackendTier
from .classifier import Classifier, RiskDecision, RoutingDecision
from .embedding import EmbeddingDecision
from .errors import ClassificationError, NoSafeBackendError
from .policy import RouterPolicy, build_sensitivity_detector, infer_sensitivity


class RoutePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    route_risk: str = "unknown"
    backend_name: str
    selected_model: str
    selected_tier: BackendTier
    decision: RoutingDecision
    reason_code: str
    fallback_used: bool = False


def _text(messages: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        if message.get("role") not in {"user", "tool"}:
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return " ".join(parts).lower()


def deterministic_capabilities(
    messages: Sequence[dict[str, Any]],
    *,
    required_capabilities: Optional[Sequence[str]] = None,
) -> list[str]:
    """Derive context-safe requirements plus capabilities parsed by the caller."""

    text = _text(messages)
    capabilities: set[str] = set()
    capabilities.update(required_capabilities or ())
    if len(text) > 6000:
        capabilities.add("long_context")
    return sorted(capabilities)


def fast_path(
    messages: Sequence[dict[str, Any]],
    *,
    explicit_sensitivity: Optional[str] = None,
    required_capabilities: Optional[Sequence[str]] = None,
    unknown_sensitivity_mode: str = "public",
    sensitivity_detector: Any = None,
) -> Optional[RoutingDecision]:
    """Classify obvious cases without spending a call on the local classifier."""

    text = _text(messages)
    sensitivity = infer_sensitivity(
        list(messages),
        explicit_sensitivity,
        unknown_default="private" if unknown_sensitivity_mode == "local_only" else "public",
        detector=sensitivity_detector,
    )
    derived_capabilities = set(
        deterministic_capabilities(messages, required_capabilities=required_capabilities)
    )
    if any(word in text for word in ("architecture", "system design", "design a platform")):
        return RoutingDecision(
            intent="architecture", complexity="high", required_capabilities=sorted(derived_capabilities | {"long_context"}),
            sensitivity=sensitivity, confidence=0.99, recommended_tier="premium_remote",
            rationale_summary="Architecture language requires stronger planning and design capability.",
        )
    if any(word in text for word in ("plan", "planning", "roadmap", "break this into steps")):
        return RoutingDecision(
            intent="planning", complexity="high", required_capabilities=sorted(derived_capabilities), sensitivity=sensitivity,
            confidence=0.98, recommended_tier="premium_remote",
            rationale_summary="Planning language is escalated for quality and decomposition risk.",
        )
    if "tool_call" in derived_capabilities:
        return RoutingDecision(
            intent="tool_use", complexity="medium", required_capabilities=sorted(derived_capabilities | {"tool_call"}),
            sensitivity=sensitivity, confidence=0.9, recommended_tier="cheap_remote",
            rationale_summary="Tool use requires a declared and measured tool-call capability.",
        )
    coding_markers = ("write code", "debug", "implement", "python", "add a function", "rename")
    high_risk_coding_markers = (
        "production", "refactor", "concurrency", "race condition", "secure", "authentication",
        "credential", "rotation", "revocation", "robust", "streaming", "cancellation", "backpressure",
        "retries", "observability", "parser", "service boundary", "distributed system", "use tools",
        "repository tools", "inspect a repository", "implement the requested change",
    )
    if any(word in text for word in coding_markers) and not any(marker in text for marker in high_risk_coding_markers):
        return RoutingDecision(
            intent="coding", complexity="medium", required_capabilities=sorted(derived_capabilities), sensitivity=sensitivity,
            confidence=0.86, recommended_tier="local",
            rationale_summary="Coding request has a deterministic medium-complexity fast path.",
        )
    if "structured_output" in derived_capabilities:
        return RoutingDecision(
            intent="structured_extraction", complexity="low", required_capabilities=sorted(derived_capabilities | {"structured_output"}),
            sensitivity=sensitivity, confidence=0.9, recommended_tier="local",
            rationale_summary="Structured-output request requires an explicitly capable model.",
        )
    obvious_routine_starts = (
        "what is ", "what does ", "define ", "translate ", "convert ",
        "summarize ", "list ", "give one ", "give two ", "explain the difference",
    )
    if (
        len(text.split()) <= 20
        and "long_context" not in derived_capabilities
        and (text in {"hello", "hi", "thanks", "thank you"} or text.startswith(obvious_routine_starts))
    ):
        return RoutingDecision(
            intent="routine", complexity="low", required_capabilities=sorted(derived_capabilities), sensitivity=sensitivity,
            confidence=0.9, recommended_tier="local",
            rationale_summary="Short request matched the deterministic routine fast path.",
        )
    return None


def apply_confidence_policy(
    decision: RoutingDecision,
    route_risk: str,
    reason_code: str,
    *,
    threshold: float,
) -> tuple[RoutingDecision, str]:
    """Apply the classifier confidence gate exactly once."""

    if decision.confidence < threshold or route_risk == "unknown":
        decision = decision.model_copy(update={"recommended_tier": "premium_remote"})
        if reason_code != "classifier_failure_fallback":
            reason_code = "low_classifier_confidence"
    return decision, reason_code


def apply_sensitivity_policy(
    decision: RoutingDecision,
    *,
    explicit_sensitivity: Optional[str],
    inferred_sensitivity: Optional[str] = None,
    unknown_sensitivity_mode: str,
) -> tuple[RoutingDecision, str]:
    """Apply explicit and inferred sensitivity/egress policy."""

    if explicit_sensitivity in {"public", "private", "confidential"}:
        decision = decision.model_copy(update={"sensitivity": explicit_sensitivity})
    elif inferred_sensitivity in {"private", "confidential"}:
        decision = decision.model_copy(update={"sensitivity": inferred_sensitivity})
    if decision.sensitivity in {"private", "confidential"}:
        return decision.model_copy(update={"recommended_tier": "local"}), "privacy_local_only"
    return decision, ""


def apply_profile_policy(
    decision: RoutingDecision,
    *,
    policy: RouterPolicy,
    tool_authority: str,
) -> tuple[RoutingDecision, str, bool]:
    """Apply opt-in profile behavior; return whether local authority is blocked."""

    if policy.profile == "forced_local":
        blocked = "tool_call" in decision.required_capabilities and not policy.local_tool_authority_allowed(tool_authority)
        if blocked:
            return decision.model_copy(update={"recommended_tier": "premium_remote"}), "local_tool_authority_required", True
        return decision.model_copy(update={"recommended_tier": "local"}), "forced_local_diagnostic", False
    if policy.profile == "forced_premium" and decision.sensitivity == "public":
        return decision.model_copy(update={"recommended_tier": "premium_remote"}), "forced_premium_control", False
    if (
        policy.profile == "aggressive_local"
        and decision.recommended_tier == "cheap_remote"
        and "tool_call" in decision.required_capabilities
        and policy.local_tool_authority_allowed(tool_authority)
    ):
        reason_code = (
            "aggressive_local_read_only_tool"
            if tool_authority == "read_only"
            else "aggressive_local_authorized_tool"
        )
        return decision.model_copy(update={"recommended_tier": "local"}), reason_code, False
    return decision, "", False


class Router:
    def __init__(
        self,
        *,
        backends: Sequence[Backend],
        classifier: Classifier,
        policy: Optional[RouterPolicy] = None,
        audit: Optional[AuditRecorder] = None,
        sensitivity_detector: Any = None,
    ) -> None:
        self.backends = list(backends)
        self.classifier = classifier
        self.policy = policy or RouterPolicy()
        self.audit = audit or AuditRecorder()
        self.sensitivity_detector = (
            sensitivity_detector
            if sensitivity_detector is not None
            else build_sensitivity_detector(self.policy.sensitivity_detector)
        )

    def _candidates(self, tier: BackendTier, decision: RoutingDecision, requested_model: Optional[str]) -> list[tuple[Backend, str]]:
        result: list[tuple[Backend, str]] = []
        for backend in self.backends:
            if backend.tier != tier or not backend.enabled or not backend.healthy:
                continue
            model = backend.model(requested_model)
            if model is None:
                continue
            if not all(model.supports(capability) for capability in decision.required_capabilities):
                continue
            result.append((backend, model.id))
        return result

    def _rejection_details(self, decision: RoutingDecision) -> dict[str, object]:
        """Return routing diagnostics without retaining request content."""

        return {
            "sensitivity": decision.sensitivity,
            "recommended_tier": decision.recommended_tier,
            "required_capabilities": sorted(decision.required_capabilities),
            "backends": [
                {
                    "name": backend.name,
                    "tier": backend.tier,
                    "healthy": backend.healthy,
                    "enabled": backend.enabled,
                    "models": [
                        {
                            "id": model.id,
                            "status": model.status,
                            "missing_capabilities": sorted(
                                capability
                                for capability in decision.required_capabilities
                                if not model.supports(capability)
                            ),
                        }
                        for model in backend.models
                    ],
                }
                for backend in self.backends
            ],
        }

    def _no_safe_backend(
        self,
        message: str,
        decision: RoutingDecision,
        *,
        reason_code: str = "no_safe_backend",
    ) -> NoSafeBackendError:
        return NoSafeBackendError(
            message,
            reason_code=reason_code,
            details=self._rejection_details(decision),
        )

    def _explicit_model(
        self, model_id: str, decision: RoutingDecision, requested_provider: Optional[str] = None
    ) -> Optional[tuple[Backend, str]]:
        matches = []
        for backend in self.backends:
            if requested_provider and backend.name != requested_provider:
                continue
            if not self.policy.tier_allowed(backend.tier, decision.sensitivity):
                continue
            model = backend.model(model_id)
            if backend.enabled and backend.healthy and model is not None:
                if all(model.supports(capability) for capability in decision.required_capabilities):
                    matches.append((backend, model.id))
        if len(matches) > 1:
            raise self._no_safe_backend(
                "explicit model is ambiguous across permitted backends",
                decision,
                reason_code="ambiguous_model_override",
            )
        return matches[0] if matches else None

    def _select(
        self,
        decision: RoutingDecision,
        *,
        requested_model: Optional[str],
        requested_provider: Optional[str],
        reason_code: str,
        affinity_tier: Optional[BackendTier] = None,
    ) -> tuple[Backend, str, bool, str]:
        if requested_model:
            match = self._explicit_model(requested_model, decision, requested_provider)
            if match is None:
                raise self._no_safe_backend("explicit model is unavailable, unhealthy, or lacks a required capability", decision)
            return match[0], match[1], False, "explicit_model_override"
        if requested_provider:
            for backend in self.backends:
                if backend.name != requested_provider or not backend.enabled or not backend.healthy:
                    continue
                if not self.policy.tier_allowed(backend.tier, decision.sensitivity):
                    continue
                model = backend.model()
                if model is not None and all(model.supports(capability) for capability in decision.required_capabilities):
                    return backend, model.id, False, "explicit_provider_override"
            raise self._no_safe_backend("explicit provider is unavailable or not permitted by policy", decision)

        tier = affinity_tier or decision.recommended_tier
        if affinity_tier is not None:
            tiers = (affinity_tier,)
        elif self.policy.profile == "forced_local":
            tiers = ("local",)
        else:
            tiers = (tier, *self.policy.fallback_tiers.get(tier, ()))
        if tier == "premium_remote" and not self.policy.allow_premium_downgrade:
            tiers = (tier,)
        for index, candidate_tier in enumerate(tiers):
            if not self.policy.tier_allowed(candidate_tier, decision.sensitivity):
                continue
            candidates = self._candidates(candidate_tier, decision, None)
            if candidates:
                return candidates[0][0], candidates[0][1], index > 0, reason_code if index == 0 else "policy_fallback"
        raise self._no_safe_backend("no healthy capable backend is permitted by policy", decision)

    def route(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        requested_model: Optional[str] = None,
        requested_provider: Optional[str] = None,
        explicit_sensitivity: Optional[str] = None,
        required_capabilities: Optional[Sequence[str]] = None,
        tool_authority: str = "none",
        affinity_tier: Optional[BackendTier] = None,
    ) -> RoutePlan:
        trace_id = new_trace_id()
        deterministic_requirements = deterministic_capabilities(
            messages,
            required_capabilities=required_capabilities,
        )
        decision = fast_path(
            messages,
            explicit_sensitivity=explicit_sensitivity,
            required_capabilities=deterministic_requirements,
            unknown_sensitivity_mode=self.policy.unknown_sensitivity_mode,
            sensitivity_detector=self.sensitivity_detector,
        )
        classifier_reason = "fast_path"
        route_risk = "routine" if decision is not None and decision.recommended_tier == "local" else "complex"
        if decision is None:
            try:
                signal = self.classifier.classify(messages)
                classifier_reason = "classifier"
                if isinstance(signal, RiskDecision):
                    route_risk = signal.route_risk
                    recommended_tier = "local" if signal.route_risk == "routine" and not signal.needs_escalation else "premium_remote"
                    decision = RoutingDecision(
                        intent="routine" if signal.route_risk == "routine" else "planning",
                        complexity="low" if signal.route_risk == "routine" else "high",
                        required_capabilities=deterministic_requirements,
                        sensitivity=infer_sensitivity(
                            list(messages),
                            explicit_sensitivity,
                            unknown_default=(
                                "private" if self.policy.unknown_sensitivity_mode == "local_only" else "public"
                            ),
                            detector=self.sensitivity_detector,
                        ),
                        confidence=signal.confidence,
                        recommended_tier=recommended_tier,
                        rationale_summary="Advisory risk classifier signal; deterministic policy remains authoritative.",
                    )
                    if isinstance(signal, EmbeddingDecision):
                        classifier_reason = f"embedding_{signal.action}"
                else:
                    decision = signal
                    route_risk = "routine" if decision.recommended_tier == "local" else "complex"
            except ClassificationError:
                route_risk = "unknown"
                decision = RoutingDecision(
                    intent="planning", complexity="high", required_capabilities=deterministic_requirements,
                    sensitivity=infer_sensitivity(
                        list(messages),
                        explicit_sensitivity,
                        unknown_default=(
                            "private" if self.policy.unknown_sensitivity_mode == "local_only" else "public"
                        ),
                        detector=self.sensitivity_detector,
                    ),
                    confidence=0.0,
                    recommended_tier="premium_remote",
                    rationale_summary="Classifier unavailable; safe escalation policy applies.",
                )
                classifier_reason = "classifier_failure_fallback"

        decision, reason = apply_confidence_policy(
            decision,
            route_risk,
            classifier_reason,
            threshold=self.policy.confidence_threshold,
        )
        decision, sensitivity_reason = apply_sensitivity_policy(
            decision,
            explicit_sensitivity=explicit_sensitivity,
            inferred_sensitivity=infer_sensitivity(
                list(messages),
                explicit_sensitivity,
                unknown_default=(
                    "private" if self.policy.unknown_sensitivity_mode == "local_only" else "public"
                ),
                detector=self.sensitivity_detector,
            ),
            unknown_sensitivity_mode=self.policy.unknown_sensitivity_mode,
        )
        if sensitivity_reason:
            reason = sensitivity_reason
        decision, profile_reason, authority_blocked = apply_profile_policy(
            decision,
            policy=self.policy,
            tool_authority=tool_authority,
        )
        if profile_reason:
            reason = profile_reason
        if affinity_tier is not None:
            decision = decision.model_copy(update={"recommended_tier": affinity_tier})
            reason = "tool_loop_affinity"

        try:
            if authority_blocked:
                raise self._no_safe_backend(
                    "forced-local diagnostic requires explicit local tool authority",
                    decision,
                    reason_code="local_tool_authority_required",
                )
            backend, model_id, fallback_used, reason = self._select(
                decision,
                requested_model=requested_model,
                requested_provider=requested_provider,
                reason_code=reason,
                affinity_tier=affinity_tier,
            )
        except NoSafeBackendError as exc:
            details = {**exc.details, "trace_id": trace_id}
            exc.details = details
            self.audit.record_rejection(
                RouteRejection(trace_id=trace_id, reason_code=exc.reason_code, details=details)
            )
            raise
        audit = self.audit.record(
            RouteAudit(
                trace_id=trace_id,
                route_risk=route_risk,
                intent=decision.intent,
                complexity=decision.complexity,
                confidence=decision.confidence,
                selected_tier=backend.tier,
                selected_model=model_id,
                reason_code=reason,
                fallback_used=fallback_used,
                tool_authority=tool_authority,
                classifier_fingerprint=getattr(self.classifier, "fingerprint", "unknown"),
            )
        )
        return RoutePlan(
            trace_id=audit.trace_id,
            route_risk=route_risk,
            backend_name=backend.name,
            selected_model=model_id,
            selected_tier=backend.tier,
            decision=decision,
            reason_code=reason,
            fallback_used=fallback_used,
        )
