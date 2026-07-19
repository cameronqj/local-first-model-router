"""Local embedding-based routing signal with conservative local support."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, Optional

import httpx
from pydantic import Field

from .classifier import RiskDecision, RouteRisk
from .errors import ClassificationError

DEFAULT_PROTOTYPES = {
    "routine": "A short, low-risk request such as a simple question, translation, summary, or small transformation.",
    "complex": "A difficult coding, architecture, planning, migration, or multi-step tool-use request that should be escalated.",
    "unknown": "An ambiguous, sensitive, unsupported, or underspecified request that should abstain and be escalated.",
}


class EmbeddingDecision(RiskDecision):
    """Similarity result that can support local routing or force escalation."""

    action: Literal["support_local", "escalate", "abstain"]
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


class EmbeddingClassifier:
    """Direct client for a local embeddings endpoint; it never calls the router."""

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

    def _embed(self, value: str) -> list[float]:
        headers = {}
        if self.api_key and "authorization" not in self.client.headers:
            headers = {"Authorization": f"Bearer {self.api_key}"}
        response = self.client.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": value},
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
            vectors = {label: self._embed(text) for label, text in self.prototypes.items()}
            dimensions = {len(vector) for vector in vectors.values()}
            if len(dimensions) != 1:
                raise ValueError("prototype embeddings have inconsistent dimensions")
            self._prototype_vectors = vectors
        return self._prototype_vectors

    @staticmethod
    def _confidence(margin: float) -> float:
        # Match the default RouterPolicy threshold; the explicit similarity and
        # margin checks remain the primary acceptance gates.
        return round(min(0.99, 0.75 + margin * 4), 4)

    def classify(self, messages: Sequence[dict[str, Any]]) -> EmbeddingDecision:
        try:
            vector = self._embed(_message_text(messages))
            prototype_vectors = self._prototypes()
            similarities = {
                label: round(_cosine(vector, prototype), 6)
                for label, prototype in prototype_vectors.items()
            }
            ordered = sorted(similarities.items(), key=lambda item: item[1], reverse=True)
            top_label = ordered[0][0]
            top_similarity = ordered[0][1]
            margin = top_similarity - ordered[1][1]
            if (
                top_label == "routine"
                and top_similarity >= self.routine_min_similarity
                and margin >= self.routine_min_margin
            ):
                return EmbeddingDecision(
                    route_risk="routine", needs_escalation=False, action="support_local",
                    confidence=self._confidence(margin), top_label=top_label,
                    top_similarity=top_similarity, margin=margin, similarities=similarities,
                )
            if (
                top_label == "complex"
                and top_similarity >= self.complex_min_similarity
                and margin >= self.complex_min_margin
            ):
                return EmbeddingDecision(
                    route_risk="complex", needs_escalation=True, action="escalate",
                    confidence=self._confidence(margin), top_label=top_label,
                    top_similarity=top_similarity, margin=margin, similarities=similarities,
                )
            return EmbeddingDecision(
                route_risk="unknown", needs_escalation=True, action="abstain",
                confidence=round(min(0.64, 0.5 + margin * 2), 4), top_label=top_label,
                top_similarity=top_similarity, margin=margin, similarities=similarities,
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ClassificationError(f"embedding classifier failed: {type(exc).__name__}") from exc
