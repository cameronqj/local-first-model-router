from local_first_model_router.classifier import FakeClassifier, RoutingDecision
from local_first_model_router.errors import NoSafeBackendError
from local_first_model_router.policy import RouterPolicy
from local_first_model_router.routing import Router


def test_premium_does_not_downgrade_without_explicit_policy(local_backend, remote_backend):
    classifier = FakeClassifier(RoutingDecision(
        intent="planning", complexity="high", required_capabilities=[], sensitivity="public",
        confidence=0.95, recommended_tier="premium_remote", rationale_summary="planning",
    ))
    remote_backend.healthy = False
    router = Router(backends=[local_backend, remote_backend], classifier=classifier, policy=RouterPolicy(allow_remote=True))
    try:
        router.route([{"role": "user", "content": "a long request " * 20}])
    except NoSafeBackendError:
        pass
    else:
        raise AssertionError("premium route must not silently downgrade")
