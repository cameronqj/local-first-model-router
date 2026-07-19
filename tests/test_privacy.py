from local_first_model_router.classifier import FakeClassifier, RoutingDecision
from local_first_model_router.policy import RouterPolicy
from local_first_model_router.routing import Router


def test_confidential_request_cannot_use_remote_only_inventory(remote_backend):
    router = Router(
        backends=[remote_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.95, recommended_tier="local", rationale_summary="test",
        )),
        policy=RouterPolicy(allow_remote=True),
    )
    try:
        router.route([{"role": "user", "content": "do this"}], explicit_sensitivity="confidential")
    except Exception as exc:
        assert exc.reason_code == "no_safe_backend"
    else:
        raise AssertionError("confidential traffic must not use the remote-only inventory")
