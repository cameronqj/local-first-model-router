import httpx
import pytest

from local_first_model_router.classifier import (
    FakeClassifier,
    LocalClassifier,
    RiskDecision,
    RoutingDecision,
)
from local_first_model_router.errors import ClassificationError


def valid_decision() -> RoutingDecision:
    return RoutingDecision(
        intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
        confidence=0.9, recommended_tier="local", rationale_summary="routine request",
    )


def valid_risk() -> RiskDecision:
    return RiskDecision(route_risk="routine", needs_escalation=False, confidence=0.9)


def test_fake_classifier_produces_schema_valid_output():
    classifier = FakeClassifier(valid_decision())
    assert classifier.classify([{"role": "user", "content": "hello"}]).intent == "routine"


def test_malformed_classifier_output_is_rejected():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

    classifier = LocalClassifier(
        base_url="http://127.0.0.1:8080/v1", model="tiny", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(ClassificationError):
        classifier.classify([{"role": "user", "content": "hello"}])


def test_bounded_json_fence_is_accepted():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"```json\n{valid_risk().model_dump_json()}\n```"}}]},
        )

    classifier = LocalClassifier(
        base_url="http://127.0.0.1:8080/v1", model="tiny", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert classifier.classify([{"role": "user", "content": "hello"}]).route_risk == "routine"


def test_classifier_uses_direct_local_endpoint_and_bounded_payload():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = request.read()
        return httpx.Response(200, json={"choices": [{"message": {"content": valid_risk().model_dump_json()}}]})

    classifier = LocalClassifier(
        base_url="http://127.0.0.1:8080/v1", model="tiny", max_tokens=42,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert classifier.classify([{"role": "user", "content": "hello"}]).route_risk == "routine"
    assert seen["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert b'"max_tokens":42' in seen["payload"]
