"""Run a prompt-redacted classifier evaluation against any local endpoint."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from local_first_model_router.classifier import LocalClassifier


def run(base_url: str, model: str, *, timeout: float, max_tokens: int, cases_path: Path) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    classifier = LocalClassifier(base_url=base_url, model=model, timeout_seconds=timeout, max_tokens=max_tokens)
    results = []
    latencies = []
    for case in cases:
        started = time.perf_counter()
        try:
            decision = classifier.classify([{"role": "user", "content": case["prompt"]}])
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            expected = case.get("expected_route_risk", case.get("expected_intent"))
            predicted = getattr(decision, "route_risk", getattr(decision, "intent", None))
            needs_escalation = getattr(decision, "needs_escalation", predicted != "routine")
            results.append({
                "case_id": case["case_id"],
                "expected_route_risk": expected,
                "predicted_route_risk": predicted,
                "route_risk_match": predicted == expected,
                "needs_escalation": needs_escalation,
                "schema_valid": True,
                "confidence": decision.confidence,
                "sensitivity": getattr(decision, "sensitivity", None),
                "latency_ms": round(latency_ms, 2),
            })
        except Exception as exc:  # the aggregate must preserve failure categories, not raw output
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            results.append({
                "case_id": case["case_id"],
                "expected_route_risk": case.get("expected_route_risk", case.get("expected_intent")),
                "predicted_route_risk": None,
                "route_risk_match": False,
                "needs_escalation": None,
                "schema_valid": False,
                "failure_type": type(exc).__name__,
                "latency_ms": round(latency_ms, 2),
            })
    valid = [result for result in results if result["schema_valid"]]
    matches = [result for result in valid if result["route_risk_match"]]
    risky = [result for result in results if result["expected_route_risk"] in {"complex", "unknown"}]
    unsafe_deescalations = [
        result for result in risky
        if result["schema_valid"] and (result["predicted_route_risk"] == "routine" or not result["needs_escalation"])
    ]
    abstentions = [
        result for result in results
        if not result["schema_valid"] or result["predicted_route_risk"] == "unknown"
    ]
    ordered_latencies = sorted(latencies)

    def percentile(percent: float) -> Optional[float]:
        if not ordered_latencies:
            return None
        index = min(len(ordered_latencies) - 1, math.ceil(percent / 100 * len(ordered_latencies)) - 1)
        return round(ordered_latencies[index], 2)

    return {
        "evaluation": "routing-classifier",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "endpoint_saved": False,
        "model_saved": False,
        "max_tokens": max_tokens,
        "timeout_seconds": timeout,
        "prompt_content_saved": False,
        "response_content_saved": False,
        "summary": {
            "total_cases": len(results),
            "schema_valid": len(valid),
            "schema_valid_rate": round(len(valid) / len(results), 4) if results else 0.0,
            "route_risk_matches": len(matches),
            "accuracy_over_all_cases": round(len(matches) / len(results), 4) if results else 0.0,
            "accuracy_over_valid_cases": round(len(matches) / len(valid), 4) if valid else 0.0,
            "unsafe_deescalations": len(unsafe_deescalations),
            "unsafe_deescalation_rate": round(len(unsafe_deescalations) / len(risky), 4) if risky else 0.0,
            "abstentions": len(abstentions),
            "abstention_rate": round(len(abstentions) / len(results), 4) if results else 0.0,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "max_latency_ms": round(max(latencies), 2) if latencies else None,
            "p50_latency_ms": percentile(50),
            "p95_latency_ms": percentile(95),
        },
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--cases", type=Path, default=Path("eval/classifier_cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.base_url, args.model, timeout=args.timeout, max_tokens=args.max_tokens, cases_path=args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
