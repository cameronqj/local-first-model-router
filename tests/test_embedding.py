import json
from pathlib import Path

import httpx
import pytest

from local_first_model_router.embedding import (
    DEFAULT_PROTOTYPES,
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    EmbeddingClassifier,
)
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
        f"{DOCUMENT_PREFIX}{DEFAULT_PROTOTYPES['routine']}": [1.0, 0.0, 0.0],
        f"{DOCUMENT_PREFIX}{DEFAULT_PROTOTYPES['complex']}": [0.0, 1.0, 0.0],
        f"{DOCUMENT_PREFIX}{DEFAULT_PROTOTYPES['unknown']}": [0.0, 0.0, 1.0],
        f"{QUERY_PREFIX}simple": [1.0, 0.0, 0.0],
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
        f"{DOCUMENT_PREFIX}{DEFAULT_PROTOTYPES['routine']}": [1.0, 0.0, 0.0],
        f"{DOCUMENT_PREFIX}{DEFAULT_PROTOTYPES['complex']}": [0.0, 1.0, 0.0],
        f"{DOCUMENT_PREFIX}{DEFAULT_PROTOTYPES['unknown']}": [0.0, 0.0, 1.0],
        f"{QUERY_PREFIX}ambiguous": [0.7, 0.7, 0.0],
    }
    classifier = EmbeddingClassifier(
        base_url="http://embedding/v1", model="embedding", client=embedding_client(vectors)
    )
    decision = classifier.classify([{"role": "user", "content": "ambiguous"}])
    assert decision.action == "escalate"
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


def test_embedding_artifact_is_versioned_and_uses_knn(tmp_path: Path):
    artifact = tmp_path / "knn.json"
    artifact.write_text(json.dumps({
        "artifact_type": "embedding_knn",
        "k": 3,
        "examples": [
            {"label": "routine", "vector": [1.0, 0.0, 0.0]},
            {"label": "routine", "vector": [0.9, 0.1, 0.0]},
            {"label": "complex", "vector": [0.0, 1.0, 0.0]},
            {"label": "unknown", "vector": [0.0, 0.0, 1.0]},
        ],
        "calibration": [{"max_margin": 1.0, "probability": 0.9}],
    }))
    vectors = {f"{QUERY_PREFIX}simple": [1.0, 0.0, 0.0]}
    classifier = EmbeddingClassifier(
        base_url="http://embedding/v1",
        model="embedding",
        artifact_path=str(artifact),
        client=embedding_client(vectors),
    )
    decision = classifier.classify([{"role": "user", "content": "simple"}])
    assert decision.action == "support_local"
    assert classifier.knn_k == 3
    assert classifier.fingerprint.startswith("sha256:")
    second_artifact = tmp_path / "knn-k2.json"
    second_artifact.write_text(artifact.read_text().replace('"k": 3', '"k": 2'))
    second_classifier = EmbeddingClassifier(
        base_url="http://embedding/v1",
        model="embedding",
        artifact_path=str(second_artifact),
        client=embedding_client(vectors),
    )
    assert second_classifier.knn_k == 2
    assert second_classifier.fingerprint != classifier.fingerprint


def test_embedding_artifact_rejects_k_larger_than_examples(tmp_path: Path):
    artifact = tmp_path / "invalid-knn.json"
    artifact.write_text(json.dumps({
        "artifact_type": "embedding_knn",
        "k": 3,
        "examples": [
            {"label": "routine", "vector": [1.0, 0.0]},
            {"label": "complex", "vector": [0.0, 1.0]},
        ],
    }))
    with pytest.raises(ValueError, match="k exceeds example count"):
        EmbeddingClassifier(base_url="http://embedding/v1", model="embedding", artifact_path=str(artifact))
