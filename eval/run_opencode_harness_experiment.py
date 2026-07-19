#!/usr/bin/env python3
"""Run one redacted OpenCode harness trial through a running router."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from math import ceil
from pathlib import Path
from typing import Any, Optional


def _json_events(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _collect_ids(value: Any, result: set[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in {"sessionid", "session_id", "session-id"} and isinstance(child, str):
                result.add(child)
            else:
                _collect_ids(child, result)
    elif isinstance(value, list):
        for child in value:
            _collect_ids(child, result)


def _audit_summary(path: Path, start_size: int) -> dict[str, Any]:
    if not path.exists():
        return {"available": False, "events": 0}
    with path.open("rb") as handle:
        handle.seek(start_size)
        lines = handle.read().decode("utf-8", errors="replace").splitlines()
    records = []
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    route_records = [record for record in records if record.get("event_type") != "route_usage"]
    usage_records = [record for record in records if record.get("event_type") == "route_usage"]
    usage_by_tier: dict[str, dict[str, int]] = {}
    token_totals = {
        bucket: {key: 0 for key in ("input_tokens", "output_tokens", "total_tokens")}
        for bucket in ("total", "local", "remote_only")
    }
    unreported_usage_count = 0
    route_latencies: list[float] = []
    route_ttft: list[float] = []
    for record in usage_records:
        tier = str(record.get("selected_tier", "unknown"))
        usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
        if record.get("accounting_status") != "reported":
            unreported_usage_count += 1
        if isinstance(record.get("latency_ms"), (int, float)):
            route_latencies.append(float(record["latency_ms"]))
        if isinstance(record.get("ttft_ms"), (int, float)):
            route_ttft.append(float(record["ttft_ms"]))
        totals = usage_by_tier.setdefault(tier, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        for key in totals:
            value = usage.get(key)
            if isinstance(value, int):
                totals[key] += value
                token_totals["total"][key] += value
                if tier == "local":
                    token_totals["local"][key] += value
                elif tier in {"cheap_remote", "premium_remote"}:
                    token_totals["remote_only"][key] += value
    route_trace_ids = {item.get("trace_id") for item in route_records if isinstance(item.get("trace_id"), str)}
    usage_trace_ids = {item.get("trace_id") for item in usage_records if isinstance(item.get("trace_id"), str)}
    return {
        "available": True,
        "events": len(route_records),
        "usage_events": len(usage_records),
        "selected_tiers": dict(Counter(item.get("selected_tier") for item in route_records if item.get("selected_tier"))),
        "selected_models": dict(Counter(item.get("selected_model") for item in route_records if item.get("selected_model"))),
        "reason_codes": dict(Counter(item.get("reason_code") for item in route_records if item.get("reason_code"))),
        "fallback_count": sum(bool(item.get("fallback_used")) for item in route_records),
        "trace_ids": sorted(route_trace_ids),
        "usage_by_tier": usage_by_tier,
        "token_totals": token_totals,
        "unaccounted_route_count": len(route_trace_ids - usage_trace_ids),
        "unreported_usage_count": unreported_usage_count,
        "route_error_count": sum(item.get("completion_status") == "provider_error" for item in usage_records),
        "route_latency_ms": _percentiles(route_latencies),
        "route_ttft_ms": _percentiles(route_ttft),
    }


def _percentiles(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"p50": None, "p95": None}
    ordered = sorted(values)
    return {
        "p50": round(ordered[min(len(ordered) - 1, ceil(0.50 * len(ordered)) - 1)], 2),
        "p95": round(ordered[min(len(ordered) - 1, ceil(0.95 * len(ordered)) - 1)], 2),
    }


def _token_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate numeric provider metadata without retaining event content."""

    totals = {
        "step_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reported_cost": 0.0,
    }
    for event in events:
        if event.get("type") != "step_finish":
            continue
        part = event.get("part")
        if not isinstance(part, dict) or not isinstance(part.get("tokens"), dict):
            continue
        tokens = part["tokens"]
        totals["step_count"] += 1
        totals["input_tokens"] += int(tokens.get("input", 0) or 0)
        totals["output_tokens"] += int(tokens.get("output", 0) or 0)
        totals["total_tokens"] += int(tokens.get("total", 0) or 0)
        totals["reasoning_tokens"] += int(tokens.get("reasoning", 0) or 0)
        cache = tokens.get("cache")
        if isinstance(cache, dict):
            totals["cache_read_tokens"] += int(cache.get("read", 0) or 0)
            totals["cache_write_tokens"] += int(cache.get("write", 0) or 0)
        cost = part.get("cost")
        if isinstance(cost, (int, float)):
            totals["reported_cost"] += float(cost)
    totals["reported_cost"] = round(totals["reported_cost"], 8)
    return totals


def _version(binary: str) -> Optional[str]:
    try:
        completed = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10, check=False)
    except OSError:
        return None
    value = (completed.stdout or completed.stderr).strip()
    return value or None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="one harness task; never written to the result")
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--model", default="local-first-router/local-first-router")
    parser.add_argument("--agent", help="optional OpenCode agent, such as explore or general")
    parser.add_argument("--opencode-bin", default="opencode")
    parser.add_argument("--router-audit", type=Path, default=Path("router-audit.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--auto", action="store_true", help="pass OpenCode's dangerous --auto flag")
    parser.add_argument("--pure", action="store_true", help="disable OpenCode plugins and MCP integrations")
    args = parser.parse_args()

    audit_size = args.router_audit.stat().st_size if args.router_audit.exists() else 0
    command = [
        args.opencode_bin, "run", "--format", "json", "--dir", str(args.project_dir),
        "--model", args.model,
    ]
    if args.pure:
        command.insert(2, "--pure")
    if args.agent:
        command.extend(["--agent", args.agent])
    if args.auto:
        command.append("--auto")
    command.append(args.prompt)

    started = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout, check=False)
        exit_code = completed.returncode
        events = _json_events(completed.stdout)
        stderr_lines = len(completed.stderr.splitlines())
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = None
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        events = _json_events(stdout)
        stderr_lines = len(stderr.splitlines())
    except OSError:
        exit_code = 127
        events = []
        stderr_lines = 1
    duration_ms = round((time.perf_counter() - started) * 1000, 2)

    session_ids: set[str] = set()
    for event in events:
        _collect_ids(event, session_ids)
    result = {
        "schema_version": 1,
        "experiment": "opencode-coding-harness",
        "opencode_version": _version(args.opencode_bin),
        "model_selector": args.model,
        "project_dir": args.project_dir.name,
        "prompt_content_saved": False,
        "response_content_saved": False,
        "raw_event_stream_saved": False,
        "auto_permissions": args.auto,
        "pure_mode": args.pure,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_ms": duration_ms,
        "event_count": len(events),
        "event_types": dict(Counter(event.get("type", "unknown") for event in events)),
        "token_usage": _token_summary(events),
        "session_ids": sorted(session_ids),
        "stderr_line_count": stderr_lines,
        "router_audit": _audit_summary(args.router_audit, audit_size),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if exit_code == 0 and not timed_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
