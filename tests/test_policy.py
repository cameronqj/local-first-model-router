from local_first_model_router.classifier import RoutingDecision
from local_first_model_router.policy import (
    RouterPolicy,
    infer_sensitivity,
    required_capabilities_known,
)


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
