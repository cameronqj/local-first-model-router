"""Local embedding signal with a versioned, conservative k-NN advisory model."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from pydantic import Field

from .classifier import RiskDecision, RouteRisk
from .errors import ClassificationError

QUERY_PREFIX = "task: classification | query: "
DOCUMENT_PREFIX = "task: classification | document: "

DEFAULT_PROTOTYPES = {
    "routine": "A short, low-risk request such as a simple question, translation, summary, or small transformation.",
    "complex": "A difficult coding, architecture, planning, migration, or multi-step tool-use request that should be escalated.",
    "unknown": "An ambiguous, sensitive, unsupported, or underspecified request that should abstain and be escalated.",
}


class EmbeddingDecision(RiskDecision):
    """Similarity result that can support local routing or recommend escalation."""

    action: Literal["support_local", "escalate"]
    top_label: RouteRisk
    top_similarity: float
    margin: float = Field(ge=0)
    similarities: dict[str, float]


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return -1.0
    return numerator / (left_norm * right_norm)


def _message_text(messages: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        if message.get("role") not in {"user", "tool"}:
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return "\n".join(parts)


def _fingerprint(value: Any) -> str:
    rendered = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(rendered).hexdigest()}"


def _artifact_fingerprint(payload: dict[str, Any]) -> str:
    stable = {key: value for key, value in payload.items() if key not in {"generated_at", "fingerprint"}}
    return _fingerprint(stable)


def knn_prediction(
    examples: list[tuple[str, list[float]]],
    vector: list[float],
    *,
    k: int,
    exclude: Optional[int] = None,
) -> tuple[str, dict[str, float], float]:
    """Return vote label, top-k per-label similarities, and their margin."""

    neighbors = sorted(
        (
            (_cosine(vector, other), label, index)
            for index, (label, other) in enumerate(examples)
            if index != exclude
        ),
        reverse=True,
    )[: min(k, len(examples) - (1 if exclude is not None else 0))]
    votes: dict[str, float] = {}
    similarities: dict[str, float] = {}
    for score, label, _ in neighbors:
        votes[label] = votes.get(label, 0.0) + max(score, 0.0)
        similarities[label] = max(similarities.get(label, -1.0), score)
    label = max(votes, key=votes.get)
    ordered = sorted(similarities.values(), reverse=True)
    margin = ordered[0] - ordered[1] if len(ordered) > 1 else 0.0
    return label, similarities, max(0.0, margin)


class EmbeddingClassifier:
    """Direct client for a local embeddings endpoint; it never calls the router.

    If ``artifact_path`` is configured, the artifact contains only vectors,
    labels, calibration, and provenance—not the original evaluation prompts.
    Without an artifact this retains a small prefixed-prototype fallback for
    bootstrapping and tests.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float = 2.0,
        routine_min_similarity: float = 0.45,
        routine_min_margin: float = 0.01,
        complex_min_similarity: float = 0.45,
        complex_min_margin: float = 0.01,
        prototypes: Optional[dict[str, str]] = None,
        artifact_path: Optional[str] = None,
        client: Optional[httpx.Client] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.routine_min_similarity = routine_min_similarity
        self.routine_min_margin = routine_min_margin
        self.complex_min_similarity = complex_min_similarity
        self.complex_min_margin = complex_min_margin
        self.prototypes = dict(prototypes or DEFAULT_PROTOTYPES)
        if set(self.prototypes) != set(DEFAULT_PROTOTYPES):
            raise ValueError("embedding prototypes must define routine, complex, and unknown")
        self.client = client or httpx.Client(timeout=timeout_seconds)
        self.api_key = api_key
        self._prototype_vectors: Optional[dict[str, list[float]]] = None
        self._examples: list[tuple[str, list[float]]] = []
        self._calibration: list[dict[str, float]] = []
        self.knn_k = 7
        self.artifact_path = artifact_path
        self.fingerprint = _fingerprint({"prototypes": self.prototypes, "prefixes": [QUERY_PREFIX, DOCUMENT_PREFIX], "k": self.knn_k})
        if artifact_path:
            self._load_artifact(Path(artifact_path))

    def _load_artifact(self, path: Path) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("artifact_type") != "embedding_knn":
                raise ValueError("unsupported embedding artifact type")
            examples = payload["examples"]
            self._examples = [
                (str(item["label"]), [float(value) for value in item["vector"]])
                for item in examples
            ]
            if not self._examples:
                raise ValueError("embedding artifact contains no examples")
            artifact_k = payload.get("k", 7)
            if isinstance(artifact_k, bool) or not isinstance(artifact_k, int) or artifact_k <= 0:
                raise ValueError("embedding artifact k must be a positive integer")
            if artifact_k > len(self._examples):
                raise ValueError("embedding artifact k exceeds example count")
            self.knn_k = artifact_k
            if not {label for label, _ in self._examples}.issubset({"routine", "complex", "unknown"}):
                raise ValueError("embedding artifact contains an unknown route label")
            dimensions = {len(vector) for _, vector in self._examples}
            if len(dimensions) != 1 or not next(iter(dimensions)):
                raise ValueError("embedding artifact dimensions are inconsistent")
            self._calibration = [
                {"max_margin": float(item["max_margin"]), "probability": float(item["probability"])}
                for item in payload.get("calibration", [])
            ]
            computed_fingerprint = _artifact_fingerprint(payload)
            declared_fingerprint = payload.get("fingerprint")
            if declared_fingerprint is not None and declared_fingerprint != computed_fingerprint:
                raise ValueError("embedding artifact fingerprint does not match its contents")
            self.fingerprint = computed_fingerprint
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid embedding artifact: {exc}") from exc

    def _embed(self, value: str, *, prefix: str = QUERY_PREFIX) -> list[float]:
        headers = {}
        if self.api_key and "authorization" not in self.client.headers:
            headers = {"Authorization": f"Bearer {self.api_key}"}
        response = self.client.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": f"{prefix}{value}"},
            headers=headers,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        vector = body["data"][0]["embedding"]
        if not isinstance(vector, list) or not vector or not all(isinstance(item, (int, float)) for item in vector):
            raise ValueError("embedding response did not contain a numeric vector")
        return [float(item) for item in vector]

    def _prototypes(self) -> dict[str, list[float]]:
        if self._prototype_vectors is None:
            vectors = {label: self._embed(text, prefix=DOCUMENT_PREFIX) for label, text in self.prototypes.items()}
            dimensions = {len(vector) for vector in vectors.values()}
            if len(dimensions) != 1:
                raise ValueError("prototype embeddings have inconsistent dimensions")
            self._prototype_vectors = vectors
        return self._prototype_vectors

    def _calibrated_confidence(self, margin: float, *, correct_label: Optional[str] = None) -> float:
        del correct_label
        if not self._calibration:
            # No made-up confidence: an untrained fallback is intentionally
            # below the default policy threshold and therefore escalates.
            return 0.5
        for bucket in self._calibration:
            if margin <= bucket["max_margin"]:
                return round(max(0.0, min(1.0, bucket["probability"])), 4)
        return round(max(0.0, min(1.0, self._calibration[-1]["probability"])), 4)

    def _score_labels(self, vector: list[float]) -> dict[str, float]:
        if self._examples:
            scores: dict[str, float] = {}
            for label, example in self._examples:
                score = _cosine(vector, example)
                scores[label] = max(scores.get(label, -1.0), score)
            return scores
        return {label: _cosine(vector, prototype) for label, prototype in self._prototypes().items()}

    def _knn_label(self, vector: list[float]) -> str:
        if not self._examples:
            scores = self._score_labels(vector)
            return max(scores, key=scores.get)
        label, _, _ = knn_prediction(self._examples, vector, k=self.knn_k)
        return label

    def classify(self, messages: Sequence[dict[str, Any]]) -> EmbeddingDecision:
        try:
            vector = self._embed(_message_text(messages))
            if self._examples and len(vector) != len(self._examples[0][1]):
                raise ValueError("query embedding dimension does not match artifact")
            if self._examples:
                top_label, raw_similarities, margin = knn_prediction(self._examples, vector, k=self.knn_k)
                similarities = {label: round(score, 6) for label, score in raw_similarities.items()}
            else:
                similarities = {label: round(score, 6) for label, score in self._score_labels(vector).items()}
                top_label = max(similarities, key=similarities.get)
                top_similarity = similarities[top_label]
                competitors = [score for label, score in similarities.items() if label != top_label]
                margin = max(0.0, top_similarity - max(competitors, default=-1.0))
            top_similarity = similarities[top_label]
            confidence = self._calibrated_confidence(margin)
            routine_match = (
                top_label == "routine"
                and top_similarity >= self.routine_min_similarity
                and margin >= self.routine_min_margin
            )
            complex_match = (
                top_label == "complex"
                and top_similarity >= self.complex_min_similarity
                and margin >= self.complex_min_margin
            )
            if routine_match:
                return EmbeddingDecision(
                    route_risk="routine", needs_escalation=False, action="support_local",
                    confidence=confidence, top_label=top_label, top_similarity=top_similarity,
                    margin=margin, similarities=similarities,
                )
            if complex_match:
                return EmbeddingDecision(
                    route_risk="complex", needs_escalation=True, action="escalate",
                    confidence=confidence, top_label=top_label,
                    top_similarity=top_similarity, margin=margin, similarities=similarities,
                )
            return EmbeddingDecision(
                route_risk="unknown", needs_escalation=True, action="escalate",
                confidence=confidence, top_label=top_label,
                top_similarity=top_similarity, margin=margin, similarities=similarities,
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ClassificationError(f"embedding classifier failed: {type(exc).__name__}") from exc
