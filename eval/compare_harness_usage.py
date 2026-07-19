#!/usr/bin/env python3
"""Compare redacted normal and forced-premium harness artifacts by token usage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _usage(result: dict[str, Any], bucket: str) -> dict[str, int]:
    audit = result.get("router_audit", {})
    totals = audit.get("token_totals", {})
    value = totals.get(bucket, {}) if isinstance(totals, dict) else {}
    if not value:
        # Keep compatibility with artifacts produced before explicit buckets.
        by_tier = audit.get("usage_by_tier", {})
        if isinstance(by_tier, dict) and bucket == "remote_only":
            value = {
                key: sum(
                    int(by_tier.get(tier, {}).get(key, 0) or 0)
                    for tier in ("cheap_remote", "premium_remote")
                    if isinstance(by_tier.get(tier), dict)
                )
                for key in ("input_tokens", "output_tokens", "total_tokens")
            }
        else:
            value = by_tier.get(bucket, {}) if isinstance(by_tier, dict) else {}
    return {
        key: int(value.get(key, 0) or 0)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }


def compare(normal: dict[str, Any], forced_premium: dict[str, Any]) -> dict[str, Any]:
    normal_remote = _usage(normal, "remote_only")
    forced_remote = _usage(forced_premium, "remote_only")
    reduction: dict[str, Any] = {}
    for key in normal_remote:
        denominator = forced_remote[key]
        reduction[key] = (
            round((denominator - normal_remote[key]) / denominator, 4)
            if denominator
            else None
        )

    def arm(result: dict[str, Any]) -> dict[str, Any]:
        audit = result.get("router_audit", {})
        return {
            "selected_tiers": audit.get("selected_tiers", {}),
            "usage_by_tier": audit.get("usage_by_tier", {}),
            "token_totals": audit.get("token_totals", {}),
            "unaccounted_route_count": audit.get("unaccounted_route_count"),
            "unreported_usage_count": audit.get("unreported_usage_count"),
            "route_error_count": audit.get("route_error_count"),
            "route_latency_ms": audit.get("route_latency_ms"),
            "route_ttft_ms": audit.get("route_ttft_ms"),
            "cost_status": "not_inferred",
        }

    return {
        "comparison": "normal_vs_forced_premium",
        "normal": arm(normal),
        "forced_premium": arm(forced_premium),
        "remote_token_delta_normal_minus_forced": {
            key: normal_remote[key] - forced_remote[key] for key in normal_remote
        },
        "remote_token_reduction_fraction": reduction,
        "interpretation": (
            "Positive remote-only token delta means normal routing sent fewer provider-reported remote tokens. "
            "A null reduction means the forced-premium denominator was zero or usage was unavailable. "
            "This does not measure task quality, local machine cost, or dollar savings."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--forced-premium", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        json.loads(args.normal.read_text(encoding="utf-8")),
        json.loads(args.forced_premium.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
