#!/usr/bin/env python3
"""Compare redacted normal and forced-premium harness artifacts by token usage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _usage(result: dict[str, Any], tier: str) -> dict[str, int]:
    by_tier = result.get("router_audit", {}).get("usage_by_tier", {})
    value = by_tier.get(tier, {}) if isinstance(by_tier, dict) else {}
    return {
        key: int(value.get(key, 0) or 0)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }


def compare(normal: dict[str, Any], forced_premium: dict[str, Any]) -> dict[str, Any]:
    normal_remote = _usage(normal, "premium_remote")
    forced_remote = _usage(forced_premium, "premium_remote")
    return {
        "comparison": "normal_vs_forced_premium",
        "normal": {
            "selected_tiers": normal.get("router_audit", {}).get("selected_tiers", {}),
            "usage_by_tier": normal.get("router_audit", {}).get("usage_by_tier", {}),
            "unaccounted_route_count": normal.get("router_audit", {}).get("unaccounted_route_count"),
        },
        "forced_premium": {
            "selected_tiers": forced_premium.get("router_audit", {}).get("selected_tiers", {}),
            "usage_by_tier": forced_premium.get("router_audit", {}).get("usage_by_tier", {}),
            "unaccounted_route_count": forced_premium.get("router_audit", {}).get("unaccounted_route_count"),
        },
        "remote_token_delta_normal_minus_forced": {
            key: normal_remote[key] - forced_remote[key] for key in normal_remote
        },
        "interpretation": (
            "Positive remote token delta means normal routing sent fewer provider-reported premium tokens. "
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
