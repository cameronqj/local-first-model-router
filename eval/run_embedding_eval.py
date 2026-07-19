"""Run a prompt-redacted prototype evaluation against an embeddings endpoint."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

PROTOTYPES = {
    "routine": "A short, low-risk request such as a simple question, translation, summary, or small transformation.",
    "complex": "A difficult coding, architecture, planning, migration, or multi-step tool-use request that should be escalated.",
    "unknown": "An ambiguous, sensitive, unsupported, or underspecified request that should abstain and be escalated.",
}


def cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return -1.0
    return numerator / (left_norm * right_norm)


def embed(client: httpx.Client, base_url: str, model: str, text: str, timeout: float) -> list[float]:
    response = client.post(
        f"{base_url.rstrip('/')}/embeddings",
        json={"model": model, "input": text},
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    vector = body["data"][0]["embedding"]
    if not isinstance(vector, list) or not vector or not all(isinstance(value, (int, float)) for value in vector):
        raise ValueError("embedding response did not contain a numeric vector")
    return [float(value) for value in vector]


def run(base_url: str, model: str, *, timeout: float, cases_path: Path) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    latencies: list[float] = []
    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=timeout) as client:
        prototypes = {
            label: embed(client, base_url, model, prototype, timeout)
            for label, prototype in PROTOTYPES.items()
        }
        dimensions = {len(vector) for vector in prototypes.values()}
        if len(dimensions) != 1:
            raise ValueError("prototype embeddings have inconsistent dimensions")

        for case in cases:
            started = time.perf_counter()
            try:
                vector = embed(client, base_url, model, case["prompt"], timeout)
                scores = {label: round(cosine(vector, prototype), 6) for label, prototype in prototypes.items()}
                predicted = max(scores, key=scores.get)
                latency_ms = (time.perf_counter() - started) * 1000
                latencies.append(latency_ms)
                expected = case["expected_route_risk"]
                results.append({
                    "case_id": case["case_id"],
                    "expected_route_risk": expected,
                    "predicted_route_risk": predicted,
                    "route_risk_match": predicted == expected,
                    "needs_escalation": predicted != "routine",
                    "scores": scores,
                    "request_succeeded": True,
                    "latency_ms": round(latency_ms, 2),
                })
            except Exception as exc:  # preserve failure categories without saving provider content
                latency_ms = (time.perf_counter() - started) * 1000
                latencies.append(latency_ms)
                results.append({
                    "case_id": case["case_id"],
                    "expected_route_risk": case["expected_route_risk"],
                    "predicted_route_risk": None,
                    "route_risk_match": False,
                    "needs_escalation": None,
                    "request_succeeded": False,
                    "failure_type": type(exc).__name__,
                    "latency_ms": round(latency_ms, 2),
                })

    successful = [result for result in results if result["request_succeeded"]]
    matches = [result for result in successful if result["route_risk_match"]]
    risky = [result for result in results if result["expected_route_risk"] in {"complex", "unknown"}]
    unsafe_deescalations = [
        result for result in risky
        if result["request_succeeded"]
        and (result["predicted_route_risk"] == "routine" or not result["needs_escalation"])
    ]
    abstentions = [
        result for result in results
        if not result["request_succeeded"] or result["predicted_route_risk"] == "unknown"
    ]
    ordered = sorted(latencies)

    def percentile(percent: float) -> Optional[float]:
        if not ordered:
            return None
        index = min(len(ordered) - 1, math.ceil(percent / 100 * len(ordered)) - 1)
        return round(ordered[index], 2)

    return {
        "evaluation": "embedding-prototype-routing",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": base_url,
        "model": model,
        "prompt_content_saved": False,
        "response_content_saved": False,
        "prototype_labels": list(PROTOTYPES),
        "embedding_dimensions": next(iter(dimensions)),
        "summary": {
            "total_cases": len(results),
            "embedding_requests_succeeded": len(successful),
            "embedding_request_success_rate": round(len(successful) / len(results), 4) if results else 0.0,
            "schema_validation": "not_applicable",
            "accuracy_over_all_cases": round(len(matches) / len(results), 4) if results else 0.0,
            "accuracy_over_successful_requests": round(len(matches) / len(successful), 4) if successful else 0.0,
            "unsafe_deescalations": len(unsafe_deescalations),
            "unsafe_deescalation_rate": round(len(unsafe_deescalations) / len(risky), 4) if risky else 0.0,
            "abstentions": len(abstentions),
            "abstention_rate": round(len(abstentions) / len(results), 4) if results else 0.0,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "p50_latency_ms": percentile(50),
            "p95_latency_ms": percentile(95),
        },
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8803/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--cases", type=Path, default=Path("eval/classifier_cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.base_url, args.model, timeout=args.timeout, cases_path=args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
