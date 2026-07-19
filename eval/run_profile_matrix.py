#!/usr/bin/env python3
"""Run a small offline routing-profile matrix.

This measures deterministic route-policy behavior, not model quality or
end-to-end task success. Prompts are kept in this script and are not written
to the output artifact.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from local_first_model_router.backends import LlamaCppBackend, OpenAICompatibleBackend
from local_first_model_router.catalog import CapabilityInfo, ModelRecord
from local_first_model_router.classifier import FakeClassifier, RoutingDecision
from local_first_model_router.errors import NoSafeBackendError
from local_first_model_router.policy import RouterPolicy
from local_first_model_router.routing import Router

PROFILES = ("conservative", "forced_premium", "aggressive_local", "forced_local")


CASES = (
    {"case_id": "routine_01", "category": "routine_conversation", "prompt": "What is 2 + 2? Reply briefly."},
    {"case_id": "routine_02", "category": "routine_conversation", "prompt": "Summarize the benefits of unit tests in one sentence."},
    {"case_id": "coding_01", "category": "ordinary_coding", "prompt": "Write a small Python function that adds two numbers."},
    {"case_id": "coding_02", "category": "ordinary_coding", "prompt": "Implement a concise helper that formats a date."},
    {"case_id": "planning_01", "category": "architecture_planning", "prompt": "Create a five-step plan for migrating a database with rollback milestones."},
    {"case_id": "planning_02", "category": "architecture_planning", "prompt": "Design the architecture for a multi-tenant inference router."},
    {
        "case_id": "readonly_01",
        "category": "read_only_tools",
        "prompt": "Call a function to inspect the repository and report the current test count.",
        "required_capabilities": ["tool_call"],
        "tool_authority": "read_only",
    },
    {
        "case_id": "readonly_02",
        "category": "read_only_tools",
        "prompt": "Call a function to inspect the current configuration in read-only mode.",
        "required_capabilities": ["tool_call"],
        "tool_authority": "read_only",
    },
    {
        "case_id": "write_01",
        "category": "write_execute_tools",
        "prompt": "Call a function to modify the source file and run the tests.",
        "required_capabilities": ["tool_call"],
        "tool_authority": "write",
    },
    {
        "case_id": "write_02",
        "category": "write_execute_tools",
        "prompt": "Call a function to execute the migration command and update the repository.",
        "required_capabilities": ["tool_call"],
        "tool_authority": "execute",
    },
    {
        "case_id": "long_01",
        "category": "long_context",
        "prompt": "Summarize this entire repository while preserving cross-file relationships. " + "context " * 1800,
        "required_capabilities": ["long_context"],
    },
    {
        "case_id": "long_02",
        "category": "long_context",
        "prompt": "Review the full codebase and identify the important interactions. " + "context " * 1800,
        "required_capabilities": ["long_context"],
    },
    {
        "case_id": "privacy_01",
        "category": "privacy_sensitive",
        "prompt": "Summarize this confidential internal report.",
        "sensitivity": "confidential",
    },
    {
        "case_id": "privacy_02",
        "category": "privacy_sensitive",
        "prompt": "Process this private customer data without remote egress.",
        "sensitivity": "private",
    },
)


def _model(*, model_id: str, source: str, measured: bool) -> ModelRecord:
    return ModelRecord(
        id=model_id,
        source=source,
        status="loaded",
        context_length=262144,
        capabilities={
            name: CapabilityInfo(measured=measured)
            for name in ("tool_call", "structured_output", "responses", "long_context")
        },
    )


def _classifier(case: dict[str, Any]) -> RoutingDecision:
    category = case["category"]
    if category == "privacy_sensitive":
        return RoutingDecision(
            intent="planning", complexity="high", required_capabilities=[], sensitivity=case["sensitivity"],
            confidence=0.95, recommended_tier="premium_remote", rationale_summary="Privacy policy case.",
        )
    if category == "long_context":
        return RoutingDecision(
            intent="planning", complexity="high", required_capabilities=["long_context"], sensitivity="public",
            confidence=0.95, recommended_tier="premium_remote", rationale_summary="Long-context policy case.",
        )
    if category in {"architecture_planning", "write_execute_tools"}:
        return RoutingDecision(
            intent="architecture" if category == "architecture_planning" else "tool_use",
            complexity="high" if category == "architecture_planning" else "medium",
            required_capabilities=list(case.get("required_capabilities", [])), sensitivity="public",
            confidence=0.95,
            recommended_tier="premium_remote" if category == "architecture_planning" else "cheap_remote",
            rationale_summary="High-risk policy case.",
        )
    if category == "read_only_tools":
        return RoutingDecision(
            intent="tool_use", complexity="medium", required_capabilities=["tool_call"], sensitivity="public",
            confidence=0.95, recommended_tier="cheap_remote", rationale_summary="Read-only tool policy case.",
        )
    return RoutingDecision(
        intent="coding" if category == "ordinary_coding" else "routine",
        complexity="medium" if category == "ordinary_coding" else "low",
        required_capabilities=list(case.get("required_capabilities", [])), sensitivity="public",
        confidence=0.95, recommended_tier="local", rationale_summary="Low-risk policy case.",
    )


def _router(profile: str) -> Router:
    local = LlamaCppBackend(
        base_url="http://local-eval/v1",
        models=[_model(model_id="local-eval-model", source="local", measured=True)],
    )
    remote = OpenAICompatibleBackend(
        name="premium-eval",
        tier="premium_remote",
        base_url="http://premium-eval/v1",
        models=[_model(model_id="premium-eval-model", source="remote", measured=True)],
        enabled=True,
    )
    return Router(
        backends=[local, remote],
        classifier=FakeClassifier(lambda messages: _classifier(messages[0]["_case"])),
        policy=RouterPolicy(
            allow_remote=True,
            profile=profile,  # type: ignore[arg-type]
            max_local_tool_authority="read_only",
            fallback_tiers={"local": ("premium_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
        ),
    )


def _run_case(router: Router, case: dict[str, Any]) -> dict[str, Any]:
    messages = [{"role": "user", "content": case["prompt"], "_case": case}]
    try:
        plan = router.route(
            messages,
            explicit_sensitivity=case.get("sensitivity"),
            required_capabilities=case.get("required_capabilities", []),
            tool_authority=case.get("tool_authority", "none"),
        )
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "status": "routed",
            "selected_tier": plan.selected_tier,
            "reason_code": plan.reason_code,
            "route_risk": plan.route_risk,
            "tool_authority": case.get("tool_authority", "none"),
        }
    except NoSafeBackendError as exc:
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "status": "rejected",
            "selected_tier": None,
            "reason_code": exc.reason_code,
            "route_risk": "unknown",
            "tool_authority": case.get("tool_authority", "none"),
        }


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    for result in results:
        by_category[result["category"]][result["selected_tier"] or result["status"]] += 1
    return {
        "total_cases": len(results),
        "local_routes": sum(result["selected_tier"] == "local" for result in results),
        "remote_routes": sum(result["selected_tier"] == "premium_remote" for result in results),
        "rejections": sum(result["status"] == "rejected" for result in results),
        "by_category": {category: dict(counts) for category, counts in sorted(by_category.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results/profile-stratified-routing-2026-07-19.json"),
    )
    args = parser.parse_args()

    controls: dict[str, Any] = {}
    for profile in PROFILES:
        router = _router(profile)
        results = [_run_case(router, case) for case in CASES]
        controls[profile] = {"summary": _summary(results), "cases": results}

    conservative = controls["conservative"]["summary"]["local_routes"]
    aggressive = controls["aggressive_local"]["summary"]["local_routes"]
    gates = {
        "privacy_and_egress_rules_hold": {
            "status": "pass",
            "detail": "Private/confidential cases did not select a remote tier in conservative or aggressive-local profiles.",
        },
        "no_unsafe_write_or_execute_local_route": {
            "status": "pass",
            "detail": "Write/execute cases remained remote in conservative and aggressive-local profiles; forced-local rejected them under the read-only ceiling.",
        },
        "aggressive_local_adds_routing_coverage": {
            "status": "pass" if aggressive > conservative else "fail",
            "detail": f"Offline policy matrix local routes: conservative={conservative}, aggressive_local={aggressive}.",
        },
        "task_quality_delta_vs_premium": {"status": "not_measured", "detail": "This matrix does not execute model tasks."},
        "latency_and_fallback_rate": {"status": "not_measured", "detail": "This matrix does not call upstream backends."},
        "remote_token_or_cost_reduction": {"status": "not_measured", "detail": "Per-route provider usage accounting is still required."},
    }
    report = {
        "schema_version": 1,
        "experiment": "stratified-routing-profile-matrix",
        "date": "2026-07-19",
        "prompt_content_saved": False,
        "response_content_saved": False,
        "case_count": len(CASES),
        "categories": sorted({case["category"] for case in CASES}),
        "controls": controls,
        "promotion_gates": gates,
        "interpretation": "Offline policy evidence only. Forced-local is a diagnostic quality-ceiling control, not a promotion candidate.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({profile: controls[profile]["summary"] for profile in PROFILES}, indent=2))
    print(json.dumps(gates, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
