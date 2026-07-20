import pytest

from local_first_model_router.audit import AuditRecorder, RouteUsage
from local_first_model_router.classifier import FakeClassifier, RiskDecision, RoutingDecision
from local_first_model_router.embedding import EmbeddingDecision
from local_first_model_router.errors import ClassificationError, NoSafeBackendError
from local_first_model_router.policy import RouterPolicy
from local_first_model_router.routing import Router, fast_path


def decision(**updates):
    values = {
        "intent": "routine", "complexity": "low", "required_capabilities": [], "sensitivity": "public",
        "confidence": 0.9, "recommended_tier": "local", "rationale_summary": "test",
    }
    values.update(updates)
    return RoutingDecision(**values)


def _two_remote_backends(remote_backend, remote_model):
    cheap_model = remote_model.model_copy(update={"id": "cheap-model", "source": "cheap-remote"})
    cheap_backend = remote_backend.__class__(
        name="cheap",
        tier="cheap_remote",
        base_url="http://cheap/v1",
        models=[cheap_model],
        enabled=True,
    )
    return cheap_backend, remote_backend


def test_routine_request_selects_local(local_backend, remote_backend):
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()))
    plan = router.route([{"role": "user", "content": "What is 2 + 2?"}])
    assert plan.selected_tier == "local"
    assert plan.reason_code == "fast_path"


def test_planning_request_escalates(local_backend, remote_backend):
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()), policy=RouterPolicy(allow_remote=True))
    plan = router.route([{"role": "user", "content": "Plan a migration roadmap."}])
    assert plan.selected_tier == "premium_remote"
    assert plan.reason_code == "fast_path"


def test_tool_request_is_not_misclassified_as_local_coding():
    decision = fast_path(
        [{"role": "user", "content": "Call a function to inspect the repository."}],
        required_capabilities=["tool_call"],
    )
    assert decision is not None
    assert decision.intent == "tool_use"
    assert decision.recommended_tier == "cheap_remote"


def test_tool_use_selects_cheap_remote_when_both_remote_tiers_are_available(
    local_backend, remote_backend, remote_model
):
    cheap_backend, premium_backend = _two_remote_backends(remote_backend, remote_model)
    audit = AuditRecorder()
    router = Router(
        backends=[local_backend, cheap_backend, premium_backend],
        classifier=FakeClassifier(decision()),
        audit=audit,
        policy=RouterPolicy(
            allow_remote=True,
            fallback_tiers={"local": ("cheap_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
        ),
    )
    plan = router.route(
        [{"role": "user", "content": "Call a function to inspect the repository."}],
        required_capabilities=["tool_call"],
        tool_authority="read_only",
    )
    assert plan.selected_tier == "cheap_remote"
    assert not plan.fallback_used
    assert audit.last() is not None
    assert audit.last().selected_tier == "cheap_remote"

    usage = RouteUsage(
        trace_id=plan.trace_id,
        selected_tier=plan.selected_tier,
        selected_model=plan.selected_model,
    )
    audit.record_usage(usage)
    assert audit.usage_events[-1].selected_tier == "cheap_remote"


def test_tool_use_falls_back_from_unhealthy_cheap_to_premium(
    local_backend, remote_backend, remote_model
):
    cheap_backend, premium_backend = _two_remote_backends(remote_backend, remote_model)
    cheap_backend.healthy = False
    router = Router(
        backends=[local_backend, cheap_backend, premium_backend],
        classifier=FakeClassifier(decision()),
        policy=RouterPolicy(
            allow_remote=True,
            fallback_tiers={"local": ("cheap_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
        ),
    )
    plan = router.route(
        [{"role": "user", "content": "Call a function to inspect the repository."}],
        required_capabilities=["tool_call"],
        tool_authority="read_only",
    )
    assert plan.selected_tier == "premium_remote"
    assert plan.fallback_used
    assert plan.reason_code == "policy_fallback"


def test_planning_stays_premium_when_cheap_remote_is_available(
    local_backend, remote_backend, remote_model
):
    cheap_backend, premium_backend = _two_remote_backends(remote_backend, remote_model)
    audit = AuditRecorder()
    router = Router(
        backends=[local_backend, cheap_backend, premium_backend],
        classifier=FakeClassifier(decision()),
        audit=audit,
        policy=RouterPolicy(
            allow_remote=True,
            fallback_tiers={"local": ("cheap_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
        ),
    )
    plan = router.route([{"role": "user", "content": "Plan a migration roadmap."}])
    assert plan.selected_tier == "premium_remote"
    assert not plan.fallback_used
    assert audit.last() is not None
    assert audit.last().selected_tier == "premium_remote"
    audit.record_usage(RouteUsage(trace_id=plan.trace_id, selected_tier=plan.selected_tier, selected_model=plan.selected_model))
    assert audit.usage_events[-1].selected_tier == "premium_remote"


def test_aggressive_local_requires_explicit_read_only_tool_authority(local_backend, remote_backend):
    policy = RouterPolicy(
        allow_remote=True,
        profile="aggressive_local",
        max_local_tool_authority="read_only",
        fallback_tiers={"local": ("premium_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
    )
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()), policy=policy)
    denied = router.route(
        [{"role": "user", "content": "Call a function to inspect the repository."}],
        required_capabilities=["tool_call"],
    )
    assert denied.selected_tier == "premium_remote"
    allowed = router.route(
        [{"role": "user", "content": "Call a function to inspect the repository."}],
        required_capabilities=["tool_call"],
        tool_authority="read_only",
    )
    assert allowed.selected_tier == "local"
    assert allowed.reason_code == "aggressive_local_read_only_tool"


def test_aggressive_local_does_not_grant_write_tool_authority(local_backend, remote_backend):
    policy = RouterPolicy(
        allow_remote=True,
        profile="aggressive_local",
        max_local_tool_authority="read_only",
        fallback_tiers={"local": ("premium_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
    )
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()), policy=policy)
    plan = router.route(
            [{"role": "user", "content": "Call a function to write the file."}],
            required_capabilities=["tool_call"],
            tool_authority="write",
    )
    assert plan.selected_tier == "premium_remote"


def test_aggressive_local_authorizes_execute_tool_authority(local_backend, remote_backend):
    policy = RouterPolicy(
        allow_remote=True,
        profile="aggressive_local",
        max_local_tool_authority="execute",
        fallback_tiers={"local": ("premium_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
    )
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()), policy=policy)
    plan = router.route(
        [{"role": "user", "content": "Call a function to write the file."}],
        required_capabilities=["tool_call"],
        tool_authority="execute",
    )
    assert plan.selected_tier == "local"
    assert plan.reason_code == "aggressive_local_authorized_tool"


@pytest.mark.parametrize(
    ("profile", "expected_tier"),
    [("conservative", "cheap_remote"), ("aggressive_local", "local"), ("forced_premium", "premium_remote")],
)
def test_tool_loop_affinity_pins_continuation_to_originating_tier(
    profile, expected_tier, local_backend, remote_backend, remote_model
):
    cheap_backend, premium_backend = _two_remote_backends(remote_backend, remote_model)
    policy = RouterPolicy(
        allow_remote=True,
        profile=profile,
        max_local_tool_authority="execute",
        fallback_tiers={"local": ("cheap_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
    )
    router = Router(
        backends=[local_backend, cheap_backend, premium_backend],
        classifier=FakeClassifier(decision()),
        policy=policy,
    )
    first = router.route(
        [{"role": "user", "content": "Call a function to inspect the repository."}],
        required_capabilities=["tool_call"],
        tool_authority="execute",
    )
    assert first.selected_tier == expected_tier
    continuation = router.route(
        [
            {"role": "user", "content": "Call a function to inspect the repository."},
            {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
            {"role": "tool", "tool_call_id": "call-1", "content": "Plan the migration next."},
        ],
        required_capabilities=["tool_call"],
        tool_authority="execute",
        affinity_tier=first.selected_tier,
    )
    assert continuation.selected_tier == expected_tier
    assert continuation.reason_code == "tool_loop_affinity"


def test_forced_premium_control_selects_premium_for_public_routine(local_backend, remote_backend):
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=FakeClassifier(decision()),
        policy=RouterPolicy(allow_remote=True, profile="forced_premium"),
    )
    plan = router.route([{"role": "user", "content": "What is 2 + 2?"}])
    assert plan.selected_tier == "premium_remote"
    assert plan.reason_code == "forced_premium_control"


def test_forced_local_is_diagnostic_and_does_not_bypass_tool_authority(local_backend, remote_backend):
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=FakeClassifier(decision(intent="planning", recommended_tier="premium_remote")),
        policy=RouterPolicy(allow_remote=True, profile="forced_local"),
    )
    plan = router.route([{"role": "user", "content": "Plan a migration roadmap."}])
    assert plan.selected_tier == "local"
    assert plan.reason_code == "forced_local_diagnostic"

    try:
        router.route(
                [{"role": "user", "content": "Call a function to execute a command."}],
                required_capabilities=["tool_call"],
                tool_authority="none",
        )
    except NoSafeBackendError as exc:
        assert "tool authority" in str(exc)
    else:
        raise AssertionError("forced-local diagnostics must not grant tool authority")


def test_high_risk_coding_request_is_left_for_advisory_escalation():
    assert fast_path([{"role": "user", "content": "Refactor a production API client."}]) is None


def test_small_rename_stays_on_coding_fast_path():
    decision = fast_path([{"role": "user", "content": "Rename this function and update its callers."}])
    assert decision is not None
    assert decision.intent == "coding"
    assert decision.recommended_tier == "local"


def test_repository_tool_implementation_does_not_use_coding_fast_path():
    assert fast_path(
        [{"role": "user", "content": "Use repository tools to implement the requested change."}]
    ) is None


def test_explicit_model_override_wins(local_backend, remote_backend):
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()))
    plan = router.route([{"role": "user", "content": "hello"}], requested_model="local-model")
    assert plan.selected_model == "local-model"
    assert plan.reason_code == "explicit_model_override"


def test_privacy_prevents_remote_routing(local_backend, remote_backend):
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision(intent="planning")), policy=RouterPolicy(allow_remote=True))
    plan = router.route([{"role": "user", "content": "confidential internal planning data"}])
    assert plan.selected_tier == "local"
    assert plan.reason_code == "privacy_local_only"


def test_low_confidence_uses_configured_safe_escalation(local_backend, remote_backend):
    router = Router(
        backends=[local_backend, remote_backend], classifier=FakeClassifier(decision(confidence=0.2)),
        policy=RouterPolicy(allow_remote=True),
    )
    plan = router.route([{"role": "user", "content": "a long ambiguous request " * 20}])
    assert plan.selected_tier == "premium_remote"
    assert plan.reason_code == "low_classifier_confidence"


def test_unavailable_local_falls_back_only_when_policy_permits(local_backend, remote_backend):
    local_backend.healthy = False
    strict = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()))
    try:
        strict.route([{"role": "user", "content": "hello"}])
    except NoSafeBackendError:
        pass
    else:
        raise AssertionError("strict local policy must not use disabled remote egress")
    permissive = Router(
        backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()),
        policy=RouterPolicy(allow_remote=True, fallback_tiers={"local": ("premium_remote",), "cheap_remote": (), "premium_remote": ()}),
    )
    plan = permissive.route([{"role": "user", "content": "hello"}])
    assert plan.selected_tier == "premium_remote"
    assert plan.fallback_used


def test_unknown_capability_prevents_unsafe_routing(local_backend, remote_backend):
    local_backend.models[0].capabilities = {}
    remote_backend.models[0].capabilities = {}
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()))
    try:
        router.route(
            [{"role": "user", "content": "extract structured output as JSON"}],
            required_capabilities=["structured_output"],
        )
    except NoSafeBackendError:
        pass
    else:
        raise AssertionError("unknown structured-output capability must not route")


def test_classifier_failure_is_bounded_and_safe(local_backend, remote_backend):
    classifier = FakeClassifier(ClassificationError("timeout"))
    router = Router(backends=[local_backend, remote_backend], classifier=classifier, policy=RouterPolicy(allow_remote=True))
    plan = router.route([{"role": "user", "content": "ambiguous long request " * 20}])
    assert classifier.calls == 1
    assert plan.selected_tier == "premium_remote"
    assert plan.reason_code == "classifier_failure_fallback"


def test_route_has_trace_and_redaction(local_backend, remote_backend):
    audit = AuditRecorder()
    router = Router(backends=[local_backend, remote_backend], classifier=FakeClassifier(decision()), audit=audit)
    plan = router.route([{"role": "user", "content": "secret-value-should-not-be-logged"}])
    event = audit.last()
    assert plan.trace_id.startswith("route-")
    assert event is not None
    assert "secret-value" not in event.model_dump_json()


def test_obvious_request_does_not_call_classifier(local_backend, remote_backend):
    classifier = FakeClassifier(RiskDecision(route_risk="complex", needs_escalation=True, confidence=0.99))
    router = Router(backends=[local_backend, remote_backend], classifier=classifier, policy=RouterPolicy(allow_remote=True))
    plan = router.route([{"role": "user", "content": "What is 2 + 2?"}])
    assert plan.route_risk == "routine"
    assert classifier.calls == 0


def test_ambiguous_short_request_calls_classifier(local_backend, remote_backend):
    classifier = FakeClassifier(RiskDecision(route_risk="unknown", needs_escalation=True, confidence=0.4))
    router = Router(backends=[local_backend, remote_backend], classifier=classifier, policy=RouterPolicy(allow_remote=True))
    plan = router.route([{"role": "user", "content": "Help me with this."}])
    assert plan.route_risk == "unknown"
    assert plan.selected_tier == "premium_remote"
    assert classifier.calls == 1


def test_ambiguous_request_uses_reduced_risk_signal(local_backend, remote_backend):
    classifier = FakeClassifier(RiskDecision(route_risk="complex", needs_escalation=True, confidence=0.88))
    router = Router(backends=[local_backend, remote_backend], classifier=classifier, policy=RouterPolicy(allow_remote=True))
    plan = router.route([{"role": "user", "content": "Please evaluate this situation and decide what should happen next. " * 8}])
    assert plan.route_risk == "complex"
    assert plan.selected_tier == "premium_remote"
    assert classifier.calls == 1


def test_embedding_supports_local_only_after_thresholded_signal(local_backend, remote_backend):
    classifier = FakeClassifier(EmbeddingDecision(
        route_risk="routine", needs_escalation=False, action="support_local", confidence=0.82,
        top_label="routine", top_similarity=0.6, margin=0.08,
        similarities={"routine": 0.6, "complex": 0.52, "unknown": 0.4},
    ))
    router = Router(backends=[local_backend, remote_backend], classifier=classifier)
    plan = router.route([{"role": "user", "content": "Please help with this unclear request."}])
    assert plan.selected_tier == "local"
    assert plan.reason_code == "embedding_support_local"


def test_deterministic_high_risk_path_cannot_be_downgraded_by_embedding(local_backend, remote_backend):
    classifier = FakeClassifier(EmbeddingDecision(
        route_risk="routine", needs_escalation=False, action="support_local", confidence=0.99,
        top_label="routine", top_similarity=0.9, margin=0.4,
        similarities={"routine": 0.9, "complex": 0.5, "unknown": 0.4},
    ))
    router = Router(backends=[local_backend, remote_backend], classifier=classifier, policy=RouterPolicy(allow_remote=True))
    plan = router.route([{"role": "user", "content": "Design the architecture for a distributed system."}])
    assert plan.selected_tier == "premium_remote"
    assert classifier.calls == 0
