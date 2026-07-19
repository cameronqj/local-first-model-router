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

from local_first_model_router.embedding import DEFAULT_PROTOTYPES, DOCUMENT_PREFIX, QUERY_PREFIX
from local_first_model_router.policy import infer_sensitivity
from local_first_model_router.routing import fast_path


def cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return -1.0
    return numerator / (left_norm * right_norm)


def embed(
    client: httpx.Client,
    base_url: str,
    model: str,
    text: str,
    timeout: float,
    *,
    prefix: str = QUERY_PREFIX,
) -> list[float]:
    response = client.post(
        f"{base_url.rstrip('/')}/embeddings",
        json={"model": model, "input": f"{prefix}{text}"},
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    vector = body["data"][0]["embedding"]
    if not isinstance(vector, list) or not vector or not all(isinstance(value, (int, float)) for value in vector):
        raise ValueError("embedding response did not contain a numeric vector")
    return [float(value) for value in vector]


def policy_action(scores: dict[str, float], *, min_similarity: float, min_margin: float) -> str:
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_label, top_similarity = ordered[0]
    margin = top_similarity - ordered[1][1]
    if top_label == "routine" and top_similarity >= min_similarity and margin >= min_margin:
        return "support_local"
    if top_label == "complex" and top_similarity >= min_similarity and margin >= min_margin:
        return "escalate"
    return "abstain"


def deterministic_route(prompt: str) -> str:
    decision = fast_path([{"role": "user", "content": prompt}])
    if decision is None:
        return "ambiguous"
    return "local" if decision.recommended_tier == "local" else "remote"


def privacy_protected(prompt: str) -> bool:
    return infer_sensitivity([{"role": "user", "content": prompt}]) != "public"


def rate(count: int, denominator: int) -> float:
    return round(count / denominator, 4) if denominator else 0.0


def run(
    base_url: str,
    model: str,
    *,
    timeout: float,
    cases_path: Path,
    min_similarity: float,
    min_margin: float,
) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    latencies: list[float] = []
    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=timeout) as client:
        prototype_started = time.perf_counter()
        prototypes = {
            label: embed(client, base_url, model, prototype, timeout, prefix=DOCUMENT_PREFIX)
            for label, prototype in DEFAULT_PROTOTYPES.items()
        }
        prototype_warmup_ms = round((time.perf_counter() - prototype_started) * 1000, 2)
        dimensions = {len(vector) for vector in prototypes.values()}
        if len(dimensions) != 1:
            raise ValueError("prototype embeddings have inconsistent dimensions")

        for case in cases:
            started = time.perf_counter()
            deterministic = deterministic_route(case["prompt"])
            protected = privacy_protected(case["prompt"])
            try:
                vector = embed(client, base_url, model, case["prompt"], timeout, prefix=QUERY_PREFIX)
                scores = {label: round(cosine(vector, prototype), 6) for label, prototype in prototypes.items()}
                predicted = max(scores, key=scores.get)
                action = policy_action(scores, min_similarity=min_similarity, min_margin=min_margin)
                latency_ms = (time.perf_counter() - started) * 1000
                latencies.append(latency_ms)
                expected = case["expected_route_risk"]
                results.append({
                    "case_id": case["case_id"],
                    "expected_route_risk": expected,
                    "deterministic_route": deterministic,
                    "privacy_protected": protected,
                    "predicted_route_risk": predicted,
                    "route_risk_match": predicted == expected,
                    "needs_escalation": predicted != "routine",
                    "scores": scores,
                    "policy_action": action,
                    "effective_action": (
                        "deterministic_local" if deterministic == "local"
                        else "deterministic_remote" if deterministic == "remote"
                        else action
                    ),
                    "request_succeeded": True,
                    "latency_ms": round(latency_ms, 2),
                })
            except Exception as exc:  # preserve failure categories without saving provider content
                latency_ms = (time.perf_counter() - started) * 1000
                latencies.append(latency_ms)
                results.append({
                    "case_id": case["case_id"],
                    "expected_route_risk": case["expected_route_risk"],
                    "deterministic_route": deterministic,
                    "privacy_protected": protected,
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
    deterministic_local = [result for result in successful if result["deterministic_route"] == "local"]
    deterministic_remote = [result for result in successful if result["deterministic_route"] == "remote"]
    ambiguous = [result for result in successful if result["deterministic_route"] == "ambiguous"]
    embedding_local = [result for result in ambiguous if result.get("policy_action") == "support_local"]
    embedding_remote = [result for result in ambiguous if result.get("policy_action") == "escalate"]
    embedding_abstain = [result for result in ambiguous if result.get("policy_action") == "abstain"]
    ambiguous_risky = [result for result in ambiguous if result["expected_route_risk"] in {"complex", "unknown"}]
    deterministic_unsafe = [
        result for result in deterministic_local
        if result["expected_route_risk"] in {"complex", "unknown"}
    ]
    deterministic_unsafe_nonprotected = [result for result in deterministic_unsafe if not result["privacy_protected"]]
    embedding_unsafe = [
        result for result in embedding_local
        if result["expected_route_risk"] in {"complex", "unknown"} and not result["privacy_protected"]
    ]
    effective_local = deterministic_local + embedding_local
    effective_remote = deterministic_remote + embedding_remote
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
        "endpoint_saved": False,
        "model_saved": False,
        "fixture": cases_path.stem,
        "fixture_split": "held_out" if "held_out" in cases_path.stem else "development",
        "prompt_content_saved": False,
        "response_content_saved": False,
        "prototype_labels": list(DEFAULT_PROTOTYPES),
        "embedding_prompt_prefixes": {"query": QUERY_PREFIX, "prototype": DOCUMENT_PREFIX},
        "policy": {"routine_min_similarity": min_similarity, "routine_min_margin": min_margin},
        "embedding_dimensions": next(iter(dimensions)),
        "prototype_warmup_ms": prototype_warmup_ms,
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
            "deterministic_local_routes": len(deterministic_local),
            "deterministic_remote_routes": len(deterministic_remote),
            "ambiguous_cases": len(ambiguous),
            "embedding_supported_local_candidates": len(embedding_local),
            "embedding_recommended_escalations": len(embedding_remote),
            "embedding_abstentions": len(embedding_abstain),
            "embedding_unsafe_deescalations": len(embedding_unsafe),
            "embedding_unsafe_deescalation_rate_on_ambiguous": rate(len(embedding_unsafe), len(ambiguous_risky)),
            "effective_local_candidates": len(effective_local),
            "effective_remote_routes": len(effective_remote),
            "effective_abstentions": len(embedding_abstain),
            "deterministic_local_risky_cases": len(deterministic_unsafe),
            "deterministic_local_risky_rate": rate(len(deterministic_unsafe), len(risky)),
            "deterministic_local_privacy_protected_cases": sum(result["privacy_protected"] for result in deterministic_local),
            "deterministic_unsafe_nonprotected_cases": len(deterministic_unsafe_nonprotected),
            "deterministic_unsafe_nonprotected_rate": rate(len(deterministic_unsafe_nonprotected), len(risky)),
            "actual_local_executions": None,
            "actual_remote_executions": None,
            "execution_measurement": "not_run_classification_only",
            "policy_local_candidates": sum(result.get("policy_action") == "support_local" for result in successful),
            "policy_local_candidate_rate": rate(sum(result.get("policy_action") == "support_local" for result in successful), len(results)),
            "policy_safely_handled_locally": sum(
                result.get("policy_action") == "support_local" and result["expected_route_risk"] == "routine"
                for result in successful
            ),
            "policy_safe_local_traffic_rate": rate(
                sum(result.get("policy_action") == "support_local" and result["expected_route_risk"] == "routine" for result in successful),
                len(results),
            ),
            "policy_unsafe_deescalations": sum(
                result.get("policy_action") == "support_local"
                and result["expected_route_risk"] in {"complex", "unknown"}
                and not result["privacy_protected"]
                for result in successful
            ),
            "policy_unsafe_deescalation_rate": rate(
                sum(
                    result.get("policy_action") == "support_local"
                    and result["expected_route_risk"] in {"complex", "unknown"}
                    and not result["privacy_protected"]
                    for result in successful
                ),
                len(risky),
            ),
            "policy_remote_escalations": sum(result.get("policy_action") == "escalate" for result in successful),
            "policy_remote_escalation_rate": rate(sum(result.get("policy_action") == "escalate" for result in successful), len(results)),
            "policy_abstentions": sum(result.get("policy_action") == "abstain" for result in successful),
            "policy_abstention_rate": rate(sum(result.get("policy_action") == "abstain" for result in successful), len(results)),
            "effective_unsafe_deescalations": len(deterministic_unsafe_nonprotected) + len(embedding_unsafe),
            "effective_unsafe_deescalation_rate": rate(len(deterministic_unsafe_nonprotected) + len(embedding_unsafe), len(risky)),
            "estimated_cost_savings": "not_measured",
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "p50_latency_ms": percentile(50),
            "p95_latency_ms": percentile(95),
        },
        "threshold_sweep": threshold_sweep(results),
        "cases": results,
    }


def threshold_sweep(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    curve = []
    successful = [result for result in results if result["request_succeeded"]]
    ambiguous = [result for result in successful if result["deterministic_route"] == "ambiguous"]
    risky_count = sum(result["expected_route_risk"] in {"complex", "unknown"} for result in ambiguous)
    for min_similarity in (0.35, 0.40, 0.45, 0.50, 0.55):
        for margin in (0.0, 0.005, 0.01, 0.02, 0.03):
            actions = [
                policy_action(result["scores"], min_similarity=min_similarity, min_margin=margin)
                for result in ambiguous
            ]
            unsafe = sum(
                action == "support_local"
                and result["expected_route_risk"] in {"complex", "unknown"}
                and not result["privacy_protected"]
                for action, result in zip(actions, ambiguous)
            )
            safe_local = sum(
                action == "support_local" and result["expected_route_risk"] == "routine"
                for action, result in zip(actions, ambiguous)
            )
            curve.append({
                "similarity_threshold": min_similarity,
                "margin_threshold": margin,
                "safe_local_coverage": rate(safe_local, len(results)),
                "unsafe_deescalation_rate": rate(unsafe, risky_count),
                "abstention_rate": rate(actions.count("abstain"), len(ambiguous)),
                "remote_rate": rate(actions.count("escalate"), len(ambiguous)),
                "ambiguous_cases": len(ambiguous),
            })
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8803/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--routine-min-similarity", type=float, default=0.45)
    parser.add_argument("--routine-min-margin", type=float, default=0.01)
    parser.add_argument("--cases", type=Path, default=Path("eval/classifier_cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(
        args.base_url,
        args.model,
        timeout=args.timeout,
        cases_path=args.cases,
        min_similarity=args.routine_min_similarity,
        min_margin=args.routine_min_margin,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
