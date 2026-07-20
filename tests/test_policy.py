import pytest

import local_first_model_router.policy as policy_module
from local_first_model_router.classifier import RoutingDecision
from local_first_model_router.errors import SensitivityDetectorError
from local_first_model_router.policy import (
    RouterPolicy,
    SessionSensitivityStore,
    ToolLoopAffinityStore,
    infer_sensitivity,
    max_sensitivity,
    required_capabilities_known,
)


class FakeSensitivityDetector:
    def __init__(self, detected: bool = True) -> None:
        self.detected = detected

    def detects(self, text: str) -> bool:
        return self.detected


def test_remote_is_disabled_by_default_and_private_is_local_only():
    policy = RouterPolicy()
    assert not policy.remote_allowed("public")
    assert not policy.remote_allowed("private")
    assert policy.tier_allowed("local", "confidential")


def test_unknown_capability_is_not_treated_as_supported():
    decision = RoutingDecision(
        intent="tool_use", complexity="medium", required_capabilities=["tool_call"], sensitivity="public",
        confidence=0.9, recommended_tier="local", rationale_summary="tool use",
    )
    assert not required_capabilities_known(decision, set())
    assert required_capabilities_known(decision, {"tool_call"})


def test_sensitive_markers_are_conservative():
    assert infer_sensitivity([{"role": "user", "content": "use this API key"}]) == "confidential"
    assert infer_sensitivity([{"role": "user", "content": "internal report"}]) == "private"


def test_optional_detector_is_advisory_and_elevates_undeclared_pii():
    detector = FakeSensitivityDetector()
    assert infer_sensitivity(
        [{"role": "user", "content": "alice@example.test"}], detector=detector
    ) == "private"
    assert infer_sensitivity(
        [{"role": "user", "content": "alice@example.test"}], "public", detector=detector
    ) == "public"
    assert infer_sensitivity(
        [{"role": "user", "content": "alice@example.test"}], "confidential", detector=detector
    ) == "confidential"


def test_presidio_mode_is_explicitly_configured():
    assert RouterPolicy().sensitivity_detector == "keyword"
    assert RouterPolicy(sensitivity_detector="presidio").sensitivity_detector == "presidio"


def test_selected_presidio_fails_closed_when_detector_cannot_initialize(monkeypatch):
    def unavailable():
        raise SensitivityDetectorError("unavailable")

    monkeypatch.setattr(policy_module, "PresidioSensitivityDetector", unavailable)
    with pytest.raises(SensitivityDetectorError):
        policy_module.build_sensitivity_detector("presidio")


def test_system_instructions_do_not_trigger_egress_sensitivity():
    assert infer_sensitivity([{"role": "system", "content": "Never expose private secrets."}]) == "public"


def test_private_filesystem_path_does_not_trigger_private_egress_policy():
    assert infer_sensitivity([{"role": "tool", "content": "<path>/private/tmp/fixture</path>"}]) == "public"


def test_tool_capability_does_not_grant_local_tool_authority():
    assert not RouterPolicy().local_tool_authority_allowed("read_only")
    assert RouterPolicy(max_local_tool_authority="read_only").local_tool_authority_allowed("read_only")
    assert not RouterPolicy(max_local_tool_authority="read_only").local_tool_authority_allowed("write")


def test_high_assurance_unknown_sensitivity_is_local_only():
    assert RouterPolicy(unknown_sensitivity_mode="local_only").unknown_sensitivity_mode == "local_only"
    assert infer_sensitivity([{"role": "user", "content": "a request with no marker"}], unknown_default="private") == "private"


def test_max_sensitivity_never_returns_a_lower_precedence_value():
    assert max_sensitivity("public", "confidential") == "confidential"
    assert max_sensitivity("confidential", "public") == "confidential"
    assert max_sensitivity("private", "private") == "private"
    assert max_sensitivity("public", "public") == "public"


def test_session_sensitivity_store_is_monotonic_within_a_session():
    store = SessionSensitivityStore()
    assert store.elevate("session-1", "public") == "public"
    assert store.elevate("session-1", "confidential") == "confidential"
    # A later public-looking turn must not undo the earlier elevation.
    assert store.elevate("session-1", "public") == "confidential"


def test_session_sensitivity_store_tracks_sessions_independently():
    store = SessionSensitivityStore()
    store.elevate("session-a", "confidential")
    assert store.elevate("session-b", "public") == "public"


def test_session_sensitivity_store_without_a_session_id_does_not_persist():
    store = SessionSensitivityStore()
    assert store.elevate(None, "confidential") == "confidential"
    assert store.elevate("", "confidential") == "confidential"
    assert len(store) == 0


def test_session_sensitivity_store_evicts_the_oldest_session_when_bounded():
    store = SessionSensitivityStore(max_sessions=2)
    store.elevate("a", "confidential")
    store.elevate("b", "public")
    store.elevate("c", "public")
    assert len(store) == 2
    # "a" was least recently touched, so it should have been evicted; its
    # earlier confidential elevation must not still be remembered.
    assert store.elevate("a", "public") == "public"


def test_session_sensitivity_store_rejects_a_non_positive_bound():
    try:
        SessionSensitivityStore(max_sessions=0)
    except ValueError:
        pass
    else:
        raise AssertionError("a store with no capacity must be rejected")


def test_tool_loop_affinity_store_is_bounded_and_lru():
    store = ToolLoopAffinityStore(max_entries=2)
    store.set("first", "local")
    store.set("second", "premium_remote")
    assert store.get("first") == "local"
    store.set("third", "cheap_remote")
    assert store.get("second") is None
    assert store.get("first") == "local"
