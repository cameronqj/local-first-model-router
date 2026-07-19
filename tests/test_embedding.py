import json

import httpx
import pytest

from local_first_model_router.embedding import DEFAULT_PROTOTYPES, EmbeddingClassifier
from local_first_model_router.errors import ClassificationError


def embedding_client(vectors):
    def handler(request: httpx.Request) -> httpx.Response:
        value = request.read()
        body = json.loads(value)
        text = body["input"]
        vector = vectors.get(text, [1.0, 0.0, 0.0])
        return httpx.Response(200, json={"data": [{"embedding": vector}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_embedding_classifier_supports_only_strong_routine_match():
    vectors = {
        DEFAULT_PROTOTYPES["routine"]: [1.0, 0.0, 0.0],
        DEFAULT_PROTOTYPES["complex"]: [0.0, 1.0, 0.0],
        DEFAULT_PROTOTYPES["unknown"]: [0.0, 0.0, 1.0],
        "simple": [1.0, 0.0, 0.0],
    }
    classifier = EmbeddingClassifier(
        base_url="http://embedding/v1", model="embedding", client=embedding_client(vectors)
    )
    decision = classifier.classify([{"role": "user", "content": "simple"}])
    assert decision.action == "support_local"
    assert decision.route_risk == "routine"
    assert decision.needs_escalation is False


def test_embedding_classifier_abstains_on_weak_match():
    vectors = {
        DEFAULT_PROTOTYPES["routine"]: [1.0, 0.0, 0.0],
        DEFAULT_PROTOTYPES["complex"]: [0.0, 1.0, 0.0],
        DEFAULT_PROTOTYPES["unknown"]: [0.0, 0.0, 1.0],
        "ambiguous": [0.7, 0.7, 0.0],
    }
    classifier = EmbeddingClassifier(
        base_url="http://embedding/v1", model="embedding", client=embedding_client(vectors)
    )
    decision = classifier.classify([{"role": "user", "content": "ambiguous"}])
    assert decision.action == "abstain"
    assert decision.route_risk == "unknown"
    assert decision.needs_escalation is True


def test_embedding_classifier_failure_is_bounded():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    classifier = EmbeddingClassifier(
        base_url="http://embedding/v1",
        model="embedding",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ClassificationError):
        classifier.classify([{"role": "user", "content": "simple"}])
