"""Advisory local routing classifier with strict bounded output."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Callable, Literal, Protocol, Union

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ClassificationError

Intent = Literal[
    "routine",
    "structured_extraction",
    "tool_use",
    "coding",
    "planning",
    "architecture",
]
Complexity = Literal["low", "medium", "high"]
Sensitivity = Literal["public", "private", "confidential"]
Tier = Literal["local", "cheap_remote", "premium_remote"]


class RoutingDecision(BaseModel):
    """Bounded classifier output; rationale is operational, never hidden reasoning."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    complexity: Complexity
    required_capabilities: list[str] = Field(default_factory=list, max_length=12)
    sensitivity: Sensitivity
    confidence: float = Field(ge=0.0, le=1.0)
    recommended_tier: Tier
    rationale_summary: str = Field(min_length=1, max_length=240)


class Classifier(Protocol):
    def classify(self, messages: Sequence[dict[str, Any]]) -> RoutingDecision:
        """Classify without going through the public router."""


class FakeClassifier:
    """Deterministic test/demo classifier."""

    def __init__(self, result: Union[RoutingDecision, Exception, Callable[[Sequence[dict[str, Any]]], RoutingDecision]]):
        self.result = result
        self.calls = 0

    def classify(self, messages: Sequence[dict[str, Any]]) -> RoutingDecision:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        if callable(self.result):
            return self.result(messages)
        return self.result


class LocalClassifier:
    """Direct client for the tiny local model; it never calls the router URL."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float = 2.0,
        max_tokens: int = 160,
        client: Union[httpx.Client, None] = None,
        api_key: Union[str, None] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.client = client or httpx.Client(timeout=timeout_seconds)
        self.api_key = api_key

    def classify(self, messages: Sequence[dict[str, Any]]) -> RoutingDecision:
        system = (
            "You are a routing classifier, not a helpful assistant. Never answer, solve, summarize, or transform "
            "the request. Classify it only. Output exactly one JSON object with exactly these keys: intent, "
            "complexity, required_capabilities, sensitivity, confidence, recommended_tier, rationale_summary. "
            "intent must be one of routine, structured_extraction, tool_use, coding, planning, architecture. "
            "complexity must be low, medium, or high. sensitivity must be public, private, or confidential. "
            "recommended_tier must be local, cheap_remote, or premium_remote. confidence is a number from 0 to 1. "
            "required_capabilities is an array of strings. rationale_summary is a short operational summary. "
            "Be conservative and prefer escalation when uncertain. Example: "
            '{"intent":"routine","complexity":"low","required_capabilities":[],"sensitivity":"public",'
            '"confidence":0.90,"recommended_tier":"local","rationale_summary":"Short low-risk request."}'
        )
        request_text = "\n".join(
            f"{message.get('role', 'message').upper()}: {message.get('content', '')}" for message in messages
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Classify this request; do not answer it.\nREQUEST_TO_CLASSIFY:\n{request_text}"},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        try:
            headers = {}
            if self.api_key and "authorization" not in self.client.headers:
                headers = {"Authorization": f"Bearer {self.api_key}"}
            response = self.client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout_seconds
            )
            response.raise_for_status()
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, str):
                cleaned = content.strip()
                if cleaned.startswith("```") and cleaned.endswith("```"):
                    cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                parsed = json.loads(cleaned)
            else:
                parsed = content
            return RoutingDecision.model_validate(parsed)
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, ValidationError) as exc:
            raise ClassificationError(f"local classifier failed: {type(exc).__name__}") from exc
