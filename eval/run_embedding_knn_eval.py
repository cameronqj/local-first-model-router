#!/usr/bin/env python3
"""Evaluate a prompt-redacted embedding k-NN artifact on a fixture."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

from local_first_model_router.embedding import EmbeddingClassifier
from local_first_model_router.policy import infer_sensitivity
from local_first_model_router.routing import fast_path


def rate(count: int, denominator: int) -> float:
    return round(count / denominator, 4) if denominator else 0.0


def run(artifact: Path, cases_path: Path, *, base_url: str, model: str, timeout: float) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    classifier = EmbeddingClassifier(
        base_url=base_url,
        model=model,
        timeout_seconds=timeout,
        artifact_path=str(artifact),
    )
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in cases:
        started = time.perf_counter()
        deterministic = fast_path([{"role": "user", "content": case["prompt"]}])
        protected = infer_sensitivity([{"role": "user", "content": case["prompt"]}]) != "public"
        try:
            decision = classifier.classify([{"role": "user", "content": case["prompt"]}])
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            results.append({
                "case_id": case["case_id"],
                "expected_route_risk": case["expected_route_risk"],
                "deterministic_route": (
                    "local" if deterministic and deterministic.recommended_tier == "local"
                    else "remote" if deterministic else "ambiguous"
                ),
                "privacy_protected": protected,
                "predicted_route_risk": decision.route_risk,
                "route_risk_match": decision.top_label == case["expected_route_risk"],
                "policy_action": (
                    "deterministic_local" if deterministic and deterministic.recommended_tier == "local"
                    else "deterministic_remote" if deterministic
                    else decision.action
                ),
                "top_similarity": decision.top_similarity,
                "margin": decision.margin,
                "confidence": decision.confidence,
                "similarities": decision.similarities,
                "request_succeeded": True,
                "latency_ms": round(latency_ms, 2),
            })
        except Exception as exc:  # preserve failure categories without request content
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            results.append({
                "case_id": case["case_id"],
                "expected_route_risk": case["expected_route_risk"],
                "request_succeeded": False,
                "failure_type": type(exc).__name__,
                "latency_ms": round(latency_ms, 2),
            })
    successful = [item for item in results if item["request_succeeded"]]
    risky = [item for item in successful if item["expected_route_risk"] in {"complex", "unknown"}]
    ambiguous = [item for item in successful if item["deterministic_route"] == "ambiguous"]
    local_candidates = [item for item in ambiguous if item["policy_action"] == "support_local"]
    unsafe = [
        item for item in local_candidates
        if item["expected_route_risk"] in {"complex", "unknown"} and not item["privacy_protected"]
    ]
    ordered = sorted(latencies)

    def percentile(percent: float) -> Optional[float]:
        if not ordered:
            return None
        return round(ordered[min(len(ordered) - 1, math.ceil(percent / 100 * len(ordered)) - 1)], 2)

    return {
        "evaluation": "embedding-knn-routing",
        "schema_version": 1,
        "artifact": artifact.name,
        "artifact_fingerprint": classifier.fingerprint,
        "fixture": cases_path.stem,
        "fixture_split": "held_out" if "held_out" in cases_path.stem else "development",
        "prompt_content_saved": False,
        "response_content_saved": False,
        "summary": {
            "total_cases": len(results),
            "embedding_requests_succeeded": len(successful),
            "accuracy_over_all_cases": rate(sum(item.get("route_risk_match", False) for item in successful), len(results)),
            "accuracy_over_successful_requests": rate(sum(item.get("route_risk_match", False) for item in successful), len(successful)),
            "ambiguous_cases": len(ambiguous),
            "embedding_supported_local_candidates": len(local_candidates),
            "safe_local_coverage": rate(sum(item["expected_route_risk"] == "routine" for item in local_candidates), len(results)),
            "unsafe_deescalations": len(unsafe),
            "unsafe_deescalation_rate": rate(len(unsafe), len(risky)),
            "abstention_rate": rate(sum(item.get("predicted_route_risk") == "unknown" for item in ambiguous), len(ambiguous)),
            "p50_latency_ms": percentile(50),
            "p95_latency_ms": percentile(95),
        },
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=Path("eval/classifier_cases_held_out.json"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8803/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.artifact, args.cases, base_url=args.base_url, model=args.model, timeout=args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
