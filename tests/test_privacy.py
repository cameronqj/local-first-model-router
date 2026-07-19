import httpx
import pytest
from fastapi.testclient import TestClient

from local_first_model_router.api import RouterService, create_app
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


# --- Multi-turn session privacy regression coverage (ADR 0014) ---
#
# A live multi-turn OpenCode evaluation showed that per-request sensitivity
# inference (infer_sensitivity classifies only the current request's own
# text) cannot hold a privacy guarantee across a session: turns 1-4 of a
# session stated a privacy phrase and routed local, but a condensed-context
# harness did not resend that phrase on turns 5-8, which were classified
# public and egressed to a remote provider before turn 9 returned to local.
# These tests pin that behavior down at the API layer, where session id
# sourcing and the sticky sensitivity store live.


def _routine_classifier() -> FakeClassifier:
    return FakeClassifier(RoutingDecision(
        intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
        confidence=0.9, recommended_tier="local", rationale_summary="test",
    ))


def _mock_backend_client(marker: str) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": marker, "choices": [{"message": {"content": marker}}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("profile", ["conservative", "aggressive_local", "forced_premium"])
def test_session_sticky_sensitivity_keeps_later_benign_turn_local(local_backend, remote_backend, profile):
    """The exact live bug: turn A states a privacy phrase, turn B is benign
    and keyword-less but shares the session id. Without stickiness, turn B's
    planning language would otherwise escalate to premium_remote under an
    allow_remote policy on every one of these profiles."""

    local_backend.client = _mock_backend_client("local-reply")
    remote_backend.client = _mock_backend_client("remote-reply")
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=_routine_classifier(),
        policy=RouterPolicy(allow_remote=True, profile=profile),
    )
    client = TestClient(create_app(RouterService(router=router)))
    headers = {"X-Local-First-Session": "opencode-session-1"}

    first = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"messages": [{"role": "user", "content": "Summarize the confidential internal report."}]},
    )
    assert first.status_code == 200
    assert first.headers["x-local-first-route-reason"] == "privacy_local_only"
    assert first.json()["choices"][0]["message"]["content"] == "local-reply"

    second = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"messages": [{"role": "user", "content": "Now help me plan a roadmap for the next step."}]},
    )
    assert second.status_code == 200
    assert second.headers["x-local-first-route-reason"] == "privacy_local_only"
    assert second.json()["choices"][0]["message"]["content"] == "local-reply"


def test_session_id_can_be_sourced_from_the_openai_user_field(local_backend, remote_backend):
    local_backend.client = _mock_backend_client("local-reply")
    remote_backend.client = _mock_backend_client("remote-reply")
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=_routine_classifier(),
        policy=RouterPolicy(allow_remote=True, profile="forced_premium"),
    )
    client = TestClient(create_app(RouterService(router=router)))

    first = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Summarize the confidential internal report."}],
            "user": "end-user-42",
        },
    )
    assert first.headers["x-local-first-route-reason"] == "privacy_local_only"

    second = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "What is 2 + 2?"}], "user": "end-user-42"},
    )
    assert second.headers["x-local-first-route-reason"] == "privacy_local_only"
    assert second.json()["choices"][0]["message"]["content"] == "local-reply"


def test_session_id_can_be_sourced_from_router_session_id_field(local_backend, remote_backend):
    local_backend.client = _mock_backend_client("local-reply")
    remote_backend.client = _mock_backend_client("remote-reply")
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=_routine_classifier(),
        policy=RouterPolicy(allow_remote=True, profile="forced_premium"),
    )
    client = TestClient(create_app(RouterService(router=router)))

    first = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Summarize the confidential internal report."}],
            "router": {"session_id": "opencode-thread-9"},
        },
    )
    assert first.headers["x-local-first-route-reason"] == "privacy_local_only"

    second = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
            "router": {"session_id": "opencode-thread-9"},
        },
    )
    assert second.headers["x-local-first-route-reason"] == "privacy_local_only"
    assert second.json()["choices"][0]["message"]["content"] == "local-reply"


def test_session_sticky_sensitivity_cannot_be_downgraded_by_a_later_explicit_public_declaration(
    local_backend, remote_backend
):
    """Sensitivity is monotonic within a session: a later request cannot
    talk its way back down to public, even by explicitly declaring it."""

    local_backend.client = _mock_backend_client("local-reply")
    remote_backend.client = _mock_backend_client("remote-reply")
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=_routine_classifier(),
        policy=RouterPolicy(allow_remote=True, profile="forced_premium"),
    )
    client = TestClient(create_app(RouterService(router=router)))
    headers = {"X-Local-First-Session": "session-monotonic"}

    first = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "messages": [{"role": "user", "content": "handle this"}],
            "router": {"sensitivity": "confidential"},
        },
    )
    assert first.headers["x-local-first-route-reason"] == "privacy_local_only"

    second = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
            "router": {"sensitivity": "public"},
        },
    )
    assert second.headers["x-local-first-route-reason"] == "privacy_local_only"
    assert second.json()["choices"][0]["message"]["content"] == "local-reply"


def test_without_a_session_id_a_later_benign_turn_is_not_pinned_local(local_backend, remote_backend):
    """Documents current, expected behavior: with no session id available
    (no header, no `user`, no `router.session_id`), there is nothing to pin,
    so a later keyword-less turn is governed only by per-request inference
    and `unknown_sensitivity_mode`. This is the residual gap operators
    should close with `unknown_sensitivity_mode=local_only` (Fix 3 /
    ADR 0004), not a claim that stickiness alone is a full solution."""

    local_backend.client = _mock_backend_client("local-reply")
    remote_backend.client = _mock_backend_client("remote-reply")
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=_routine_classifier(),
        policy=RouterPolicy(allow_remote=True, profile="forced_premium"),
    )
    client = TestClient(create_app(RouterService(router=router)))

    first = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Summarize the confidential internal report."}]},
    )
    assert first.headers["x-local-first-route-reason"] == "privacy_local_only"

    second = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "What is 2 + 2?"}]},
    )
    assert second.headers["x-local-first-route-reason"] == "forced_premium_control"
    assert second.json()["choices"][0]["message"]["content"] == "remote-reply"


def test_unknown_sensitivity_mode_local_only_routes_a_keywordless_request_local_without_a_session(
    local_backend, remote_backend
):
    """Fix 3: `unknown_sensitivity_mode=local_only` is the documented
    privacy-workload default and prevents the leak even for a single
    keyword-less request with no session id at all."""

    local_backend.client = _mock_backend_client("local-reply")
    remote_backend.client = _mock_backend_client("remote-reply")
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=_routine_classifier(),
        policy=RouterPolicy(allow_remote=True, profile="forced_premium", unknown_sensitivity_mode="local_only"),
    )
    client = TestClient(create_app(RouterService(router=router)))

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "What is 2 + 2?"}]},
    )
    assert response.status_code == 200
    assert response.headers["x-local-first-route-reason"] == "privacy_local_only"
    assert response.json()["choices"][0]["message"]["content"] == "local-reply"
