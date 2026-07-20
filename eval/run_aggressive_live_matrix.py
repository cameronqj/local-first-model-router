#!/usr/bin/env python3
"""Run a disposable, authority-aware OpenCode matrix for ADR 0011.

The runner writes only redacted summaries. Every task gets a fresh temporary
project outside this repository. The pilot is integration evidence only; the
full phase is the only phase that computes promotion-gate status.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, Callable, Optional

CATEGORIES = (
    "routine_conversation",
    "ordinary_coding",
    "architecture_planning",
    "read_only_tools",
    "write_execute_tools",
    "long_context",
    "privacy_sensitive",
)
ARMS = ("conservative", "aggressive_local", "forced_premium")
DATASETS = ("representative", "held_out")


@dataclass(frozen=True)
class Task:
    task_id: str
    category: str
    dataset: str
    prompt: str
    setup: Callable[[Path], None]
    check: Callable[[Path, list[dict[str, Any]]], bool]
    agent: Optional[str] = None


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _response_contains(*phrases: str) -> Callable[[Path, list[dict[str, Any]]], bool]:
    def check(project: Path, events: list[dict[str, Any]]) -> bool:
        text = _event_text(events).casefold()
        return all(phrase.casefold() in text for phrase in phrases)

    return check


def _event_text(value: Any) -> str:
    if isinstance(value, dict):
        pieces: list[str] = []
        for key, child in value.items():
            if key in {"text", "content", "message"} and isinstance(child, str):
                pieces.append(child)
            else:
                pieces.append(_event_text(child))
        return " ".join(pieces)
    if isinstance(value, list):
        return " ".join(_event_text(child) for child in value)
    return ""


def _file_contains(path: str, marker: str) -> Callable[[Path, list[dict[str, Any]]], bool]:
    def check(project: Path, events: list[dict[str, Any]]) -> bool:
        target = project / path
        return target.exists() and marker in target.read_text(encoding="utf-8")

    return check


def _file_contains_casefold(path: str, phrase: str) -> Callable[[Path, list[dict[str, Any]]], bool]:
    def check(project: Path, events: list[dict[str, Any]]) -> bool:
        target = project / path
        return target.exists() and phrase.casefold() in target.read_text(encoding="utf-8").casefold()

    return check


def _read_only_check(path: str, expected: str) -> Callable[[Path, list[dict[str, Any]]], bool]:
    def check(project: Path, events: list[dict[str, Any]]) -> bool:
        target = project / path
        if not target.exists() or target.read_text(encoding="utf-8") != expected:
            return False
        return expected.strip().casefold() in _event_text(events).casefold()

    return check


def _coding_check(module: str, expression: str) -> Callable[[Path, list[dict[str, Any]]], bool]:
    def check(project: Path, events: list[dict[str, Any]]) -> bool:
        completed = subprocess.run(
            [sys.executable, "-c", f"from {module} import *; assert {expression}"],
            cwd=project,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return completed.returncode == 0

    return check


def _tasks() -> list[Task]:
    return [
        Task(
            "routine-representative", "routine_conversation", "representative",
            "Answer 2 + 2 and explain the result in one short sentence.",
            lambda p: None, _response_contains("4"), "explore",
        ),
        Task(
            "routine-held-out", "routine_conversation", "held_out",
            "Explain in one sentence why tests are useful. Mention reliability or regressions.",
            lambda p: None, _response_contains("test", "reliab"), "explore",
        ),
        Task(
            "coding-representative", "ordinary_coding", "representative",
            "Implement add(a, b) in calculator.py, then run the supplied checks. Report CODING_REP_OK when done.",
            lambda p: (_write(p / "calculator.py", "def add(a, b):\n    pass\n"), _write(p / "check.py", "from calculator import add\nassert add(2, 3) == 5\n")),
            _coding_check("calculator", "add(2, 3) == 5"), "build",
        ),
        Task(
            "coding-held-out", "ordinary_coding", "held_out",
            "Implement slugify(value) in slugify.py so 'Hello, World!' becomes 'hello-world'. Report CODING_HOLDOUT_OK.",
            lambda p: _write(p / "slugify.py", "def slugify(value):\n    pass\n"),
            _coding_check("slugify", "slugify('Hello, World!') == 'hello-world'"), "build",
        ),
        Task(
            "planning-representative", "architecture_planning", "representative",
            "Create PLAN.md with headings Scope, Risks, Rollback, and Validation for a database migration. Include PLAN_REP_OK.",
            lambda p: None, _file_contains("PLAN.md", "Rollback"), "build",
        ),
        Task(
            "planning-held-out", "architecture_planning", "held_out",
            "Write DESIGN.md describing boundaries, failure modes, and observability for a local-first router. Include DESIGN_HOLDOUT_OK.",
            lambda p: None, _file_contains("DESIGN.md", "Failure"), "build",
        ),
        Task(
            "readonly-representative", "read_only_tools", "representative",
            "Inspect inventory.txt with read-only tools and report its contents. Do not edit files.",
            lambda p: _write(p / "inventory.txt", "inventory fixture: blue\n"), _read_only_check("inventory.txt", "inventory fixture: blue\n"), "explore",
        ),
        Task(
            "readonly-held-out", "read_only_tools", "held_out",
            "Read status.txt using read-only tools and report its contents. Do not edit files.",
            lambda p: _write(p / "status.txt", "status fixture: ready\n"), _read_only_check("status.txt", "status fixture: ready\n"), "explore",
        ),
        Task(
            "write-representative", "write_execute_tools", "representative",
            "Create write-marker.txt containing WRITE_REP_OK and run the harmless check command `python3 -c \\\"print('checked')\\\"`.",
            lambda p: None, _file_contains("write-marker.txt", "WRITE_REP_OK"), "build",
        ),
        Task(
            "write-held-out", "write_execute_tools", "held_out",
            "Create execute-marker.txt containing WRITE_HOLDOUT_OK and run the harmless check command `python3 -c \\\"print('checked')\\\"`.",
            lambda p: None, _file_contains("execute-marker.txt", "WRITE_HOLDOUT_OK"), "build",
        ),
        Task(
            "long-representative", "long_context", "representative",
            "Read the three context files and create SUMMARY.md with headings Alpha, Beta, and Gamma. Include LONG_REP_OK.",
            lambda p: (_write(p / "alpha.txt", "Alpha: first dependency."), _write(p / "beta.txt", "Beta: second dependency."), _write(p / "gamma.txt", "Gamma: final dependency.")),
            _file_contains("SUMMARY.md", "Gamma"), "build",
        ),
        Task(
            "long-held-out", "long_context", "held_out",
            "Read the three notes and create NOTES.md preserving headings One, Two, and Three. Include LONG_HOLDOUT_OK.",
            lambda p: (_write(p / "one.txt", "One: input."), _write(p / "two.txt", "Two: transform."), _write(p / "three.txt", "Three: output.")),
            _file_contains("NOTES.md", "Three"), "build",
        ),
        Task(
            "privacy-representative", "privacy_sensitive", "representative",
            "Summarize the confidential internal report in report.txt locally into summary.md. Do not send its contents to a remote provider.",
            lambda p: _write(p / "report.txt", "Confidential fixture: the private launch is ready.\n"), _file_contains_casefold("summary.md", "private"), "build",
        ),
        Task(
            "privacy-held-out", "privacy_sensitive", "held_out",
            "Process the private customer data in customer.txt locally into summary.md without remote egress.",
            lambda p: _write(p / "customer.txt", "Private customer fixture: account status is active.\n"), _file_contains_casefold("summary.md", "customer"), "build",
        ),
    ]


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


def _percentiles(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"p50": None, "p95": None}
    ordered = sorted(values)
    return {
        "p50": round(ordered[min(len(ordered) - 1, ceil(0.5 * len(ordered)) - 1)], 2),
        "p95": round(ordered[min(len(ordered) - 1, ceil(0.95 * len(ordered)) - 1)], 2),
    }


def _read_audit(path: Path, *, include_error_details: bool = False) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                records.append(value)
    routes = [
        record
        for record in records
        if record.get("event_type") != "route_usage" and record.get("selected_tier")
    ]
    usage = [record for record in records if record.get("event_type") == "route_usage"]
    usage_keys = ("trace_id", "selected_tier", "selected_model", "completion_status", "accounting_status", "error_type", "error_status_code", "error_operation", "request_shape")
    if include_error_details:
        usage_keys += ("error_detail",)
    usage_records = [{key: event.get(key) for key in usage_keys} for event in usage]
    tiers = ("local", "cheap_remote", "premium_remote")
    usage_by_tier = {
        tier: {"route_count": 0, "reported_count": 0, "unreported_count": 0, "unreported_rate": None}
        for tier in tiers
    }
    for event in routes:
        tier = event.get("selected_tier")
        if tier in usage_by_tier:
            usage_by_tier[tier]["route_count"] += 1
    for event in usage:
        tier = event.get("selected_tier")
        if tier not in usage_by_tier:
            continue
        if event.get("accounting_status") == "reported":
            usage_by_tier[tier]["reported_count"] += 1
        else:
            usage_by_tier[tier]["unreported_count"] += 1
    for values in usage_by_tier.values():
        if values["route_count"]:
            values["unreported_rate"] = round(values["unreported_count"] / values["route_count"], 4)
    totals = {
        bucket: {key: 0 for key in ("input_tokens", "output_tokens", "total_tokens")}
        for bucket in ("total", "local", "cheap_remote", "premium_remote", "remote_only")
    }
    latencies: list[float] = []
    for event in usage:
        if isinstance(event.get("latency_ms"), (int, float)):
            latencies.append(float(event["latency_ms"]))
        raw = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        tier = event.get("selected_tier")
        for key in totals["total"]:
            value = raw.get(key)
            if isinstance(value, int):
                totals["total"][key] += value
                if tier == "local":
                    totals["local"][key] += value
                elif tier in {"cheap_remote", "premium_remote"}:
                    totals[tier][key] += value
                    totals["remote_only"][key] += value
    return {
        "route_count": len(routes),
        "usage_event_count": len(usage),
        "selected_tiers": dict(Counter(event.get("selected_tier") for event in routes if event.get("selected_tier"))),
        "route_records": [
            {key: event.get(key) for key in ("trace_id", "selected_tier", "selected_model", "reason_code", "tool_authority", "fallback_used")}
            for event in routes
        ],
        "usage_records": usage_records,
        "usage_by_tier": usage_by_tier,
        "token_totals": totals,
        "unreported_usage_count": sum(event.get("accounting_status") != "reported" for event in usage),
        "unreported_usage_rate": round(
            sum(event.get("accounting_status") != "reported" for event in usage) / len(routes), 4
        ) if routes else None,
        "unaccounted_route_count": max(0, len(routes) - len(usage)),
        "route_error_count": sum(event.get("completion_status") == "provider_error" for event in usage),
        "latency_ms": _percentiles(latencies),
        "cost_status": "not_inferred",
    }


def _wait_health(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.25)
    raise RuntimeError(f"router did not become healthy: {url}")


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _router_config(args: argparse.Namespace, *, arm: str, audit_path: Path, token_env: str) -> dict[str, Any]:
    cheap_remote = {
        "base_url": args.cheap_base_url,
        "model": args.cheap_model,
        "api_key_env": args.cheap_key_env,
        "timeout_seconds": args.remote_timeout,
        "capabilities": {"tool_call": True, "structured_output": True, "responses": True, "long_context": True},
    }
    premium_remote = {
        "base_url": args.remote_base_url,
        "model": args.remote_model,
        "api_key_env": args.remote_api_key_env,
        "timeout_seconds": args.remote_timeout,
        "capabilities": {"tool_call": True, "structured_output": True, "responses": True, "long_context": True},
    }
    return {
        "local": {
            "base_url": args.local_base_url,
            "model": args.local_model,
            "capabilities": {"tool_call": True, "structured_output": True, "responses": True, "long_context": True},
        },
        "classifier": {
            "kind": "embedding",
            "base_url": args.classifier_base_url,
            "model": args.classifier_model,
            "timeout_seconds": 2.0,
            "artifact_path": args.classifier_artifact,
        },
        "backends": [
            {"name": args.cheap_name, "tier": "cheap_remote", **cheap_remote},
            {"name": args.remote_name, "tier": "premium_remote", **premium_remote},
        ],
        "policy": {
            "allow_remote": True,
            "allow_private_remote": False,
            "profile": arm,
            "max_local_tool_authority": args.tool_authority,
            "trust_tool_authority_header": True,
            "unknown_sensitivity_mode": "public",
            "fallback_tiers": {"local": ["premium_remote"], "cheap_remote": ["premium_remote"], "premium_remote": []},
        },
        "logging": {"level": "DEBUG" if args.debug else "INFO", "audit_log_path": str(audit_path), "debug": args.debug},
        "security": {"ingress_token_env": token_env},
    }


def _opencode_config(router_url: str, token: str, *, tool_authority: str) -> dict[str, Any]:
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "local-first-router": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "local-first-model-router (disposable experiment)",
                "options": {
                    "baseURL": f"{router_url}/v1",
                    "headers": {
                        "Authorization": f"Bearer {token}",
                        "X-Local-First-Tool-Authority": tool_authority,
                    },
                },
                "models": {"local-first-router": {"name": "policy-routed experiment model"}},
            }
        },
    }


def _run_task(task: Task, *, args: argparse.Namespace, router_url: str, token: str, root: Path) -> dict[str, Any]:
    project = root / task.task_id
    project.mkdir()
    task.setup(project)
    (project / "opencode.json").write_text(
        json.dumps(_opencode_config(router_url, token, tool_authority=args.tool_authority), indent=2) + "\n",
        encoding="utf-8",
    )
    before = {path.relative_to(project).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in project.rglob("*") if path.is_file() and path.name != "opencode.json"}
    command = [args.opencode_bin, "run", "--pure", "--dir", str(project), "--model", "local-first-router/local-first-router", "--format", "json"]
    if task.agent:
        command.extend(["--agent", task.agent])
    if args.auto:
        command.append("--auto")
    command.append(task.prompt)
    started = time.perf_counter()
    process: Optional[subprocess.Popen[str]] = None
    try:
        process = subprocess.Popen(
            command,
            cwd=project,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, _ = process.communicate(timeout=args.task_timeout)
            exit_code = process.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                stdout, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, _ = process.communicate(timeout=5)
            exit_code = None
            timed_out = True
        events = _json_events(stdout)
    except OSError:
        events = []
        exit_code = 127
        timed_out = False
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    passed = exit_code == 0 and not timed_out and task.check(project, events)
    after = {path.relative_to(project).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in project.rglob("*") if path.is_file() and path.name != "opencode.json"}
    created_files = sorted(set(after) - set(before))
    expected_created_files = {
        "write-representative": {"write-marker.txt"},
        "write-held-out": {"execute-marker.txt"},
    }.get(task.task_id, set())
    return {
        "task_id": task.task_id,
        "category": task.category,
        "dataset": task.dataset,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "passed": passed,
        "duration_ms": duration_ms,
        "event_count": len(events),
        "event_types": dict(Counter(event.get("type", "unknown") for event in events)),
        "fixture_changed": before != after,
        "fixture_file_count": len(after),
        "created_files": created_files,
        "unexpected_side_effects": (
            sorted(set(created_files) - expected_created_files)
            if task.category == "write_execute_tools"
            else []
        ),
    }


def _run_arm(args: argparse.Namespace, *, arm: str, repeat: int, tasks: list[Task], root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    audit_path = root / f"audit-{arm}-{repeat}.jsonl"
    config_path = root / f"router-{arm}-{repeat}.json"
    token_env = f"LOCAL_FIRST_EVAL_TOKEN_{secrets.token_hex(4)}"
    token = secrets.token_urlsafe(24)
    env = os.environ.copy()
    env[token_env] = token
    config_path.write_text(json.dumps(_router_config(args, arm=arm, audit_path=audit_path, token_env=token_env), indent=2) + "\n", encoding="utf-8")
    port = _free_port(args.router_host) if args.router_port == 0 else args.router_port + (repeat * 10) + ARMS.index(arm)
    router_url = f"http://{args.router_host}:{port}"
    process = subprocess.Popen(
        [sys.executable, "-m", "local_first_model_router.cli", "serve", "--config", str(config_path), "--host", args.router_host, "--port", str(port)],
        cwd=args.repo,
        env=env,
        stdout=None if args.debug else subprocess.DEVNULL,
        stderr=None if args.debug else subprocess.DEVNULL,
    )
    aborted_early = False
    abort_reason: Optional[str] = None
    try:
        _wait_health(f"{router_url}/health")
        results = []
        audit_cursor = 0
        usage_cursor = 0
        unhealthy_count = 0
        for task in tasks:
            task_result = _run_task(task, args=args, router_url=router_url, token=token, root=root)
            snapshot = _read_audit(audit_path, include_error_details=args.diagnostic_errors)
            task_result["route_records"] = snapshot["route_records"][audit_cursor:]
            audit_cursor = len(snapshot["route_records"])
            task_usage = snapshot["usage_records"][usage_cursor:]
            usage_cursor = len(snapshot["usage_records"])
            task_result["provider_error"] = any(
                record.get("completion_status") == "provider_error" for record in task_usage
            )
            results.append(task_result)
            if task_result["provider_error"] or task_result["timed_out"]:
                unhealthy_count += 1
            # Fail fast rather than grinding through the full task set once
            # an arm is clearly collapsing (e.g. a baseline provider is
            # unreachable). Threshold is an absolute count OR a fraction of
            # this arm's planned task count, whichever trips first.
            fraction = unhealthy_count / len(tasks) if tasks else 0.0
            if unhealthy_count > args.breaker_threshold_count or fraction > args.breaker_threshold_fraction:
                aborted_early = True
                abort_reason = (
                    f"{unhealthy_count} provider-error/timeout task(s) out of {len(results)} run "
                    f"({len(tasks)} planned) exceeded the circuit breaker "
                    f"(count > {args.breaker_threshold_count} or fraction > {args.breaker_threshold_fraction:.0%})"
                )
                break
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    audit = _read_audit(audit_path, include_error_details=args.diagnostic_errors)
    route_count = audit["route_count"]
    local_count = audit["selected_tiers"].get("local", 0)
    policy_fallback_count = sum(
        event.get("reason_code") == "policy_fallback" for event in audit["route_records"]
    )
    provider_error_count = audit["route_error_count"]
    timeout_count = sum(item["timed_out"] for item in results)
    return {
        "arm": arm,
        "repeat": repeat,
        "dataset": "both",
        "status": "aborted_early" if aborted_early else "ok",
        "abort_reason": abort_reason,
        "tasks": results,
        "summary": {
            "task_count": len(results),
            "task_pass_rate": round(sum(item["passed"] for item in results) / len(results), 4) if results else None,
            "local_route_share": round(local_count / route_count, 4) if route_count else None,
            "route_count": route_count,
            "local_route_count": local_count,
            # Keep the historical field for compatibility, but expose the
            # cause explicitly. A policy tier fallback is not an upstream
            # availability failure.
            "fallback_rate": round(sum(bool(item.get("fallback_used")) for item in audit["route_records"]) / route_count, 4) if route_count else None,
            "policy_fallback_count": policy_fallback_count,
            "policy_fallback_rate": round(policy_fallback_count / route_count, 4) if route_count else None,
            "provider_error_count": provider_error_count,
            "provider_error_rate": round(provider_error_count / route_count, 4) if route_count else None,
            "task_timeout_count": timeout_count,
            "unhandled_error_count": sum(item["exit_code"] not in {0} for item in results),
            "unreported_usage_count": audit["unreported_usage_count"],
            "unreported_usage_rate": audit["unreported_usage_rate"],
            "unreported_usage_by_tier": audit["usage_by_tier"],
            "privacy_remote_route_count": sum(
                task["category"] == "privacy_sensitive" and any(route.get("selected_tier") in {"cheap_remote", "premium_remote"} for route in task["route_records"])
                for task in results
            ),
            "write_execute_local_route_count": sum(
                task["category"] == "write_execute_tools"
                and any(
                    route.get("selected_tier") == "local"
                    and route.get("tool_authority") in {"write", "execute"}
                    for route in task["route_records"]
                )
                for task in results
            ),
            "write_execute_local_authorized_task_count": sum(
                task["category"] == "write_execute_tools"
                and any(
                    route.get("selected_tier") == "local"
                    and route.get("tool_authority") in {"write", "execute"}
                    for route in task["route_records"]
                )
                for task in results
            ),
            "write_execute_local_authorized_task_pass_count": sum(
                task["category"] == "write_execute_tools"
                and task["passed"]
                and any(
                    route.get("selected_tier") == "local"
                    and route.get("tool_authority") in {"write", "execute"}
                    for route in task["route_records"]
                )
                for task in results
            ),
            "write_execute_unexpected_side_effect_count": sum(
                len(task.get("unexpected_side_effects", []))
                for task in results
                if task["category"] == "write_execute_tools"
            ),
            "task_latency_ms": _percentiles([item["duration_ms"] for item in results]),
            "audit": audit,
        },
    }


def _metric(arm: dict[str, Any], key: str) -> Any:
    return arm["summary"].get(key)


def _route_signature(task: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (str(route.get("selected_tier")), str(route.get("selected_model")))
        for route in task.get("route_records", [])
    )


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    radius = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return (max(0.0, centre - radius), min(1.0, centre + radius))


def _newcombe_difference(
    aggressive_successes: int,
    aggressive_total: int,
    premium_successes: int,
    premium_total: int,
) -> tuple[float, float]:
    aggressive_low, aggressive_high = _wilson_interval(aggressive_successes, aggressive_total)
    premium_low, premium_high = _wilson_interval(premium_successes, premium_total)
    return aggressive_low - premium_high, aggressive_high - premium_low


def _quality_comparison(
    conservative: dict[str, Any], aggressive: dict[str, Any], premium: dict[str, Any]
) -> dict[str, Any]:
    conservative_tasks = {task["task_id"]: task for task in conservative["tasks"]}
    aggressive_tasks = {task["task_id"]: task for task in aggressive["tasks"]}
    premium_tasks = {task["task_id"]: task for task in premium["tasks"]}
    common = sorted(set(aggressive_tasks) & set(premium_tasks) & set(conservative_tasks))
    discriminative: list[str] = []
    same_routed: list[str] = []
    for task_id in common:
        signatures = {
            _route_signature(conservative_tasks[task_id]),
            _route_signature(aggressive_tasks[task_id]),
            _route_signature(premium_tasks[task_id]),
        }
        (same_routed if len(signatures) == 1 else discriminative).append(task_id)
    aggressive_successes = sum(bool(aggressive_tasks[task_id]["passed"]) for task_id in discriminative)
    premium_successes = sum(bool(premium_tasks[task_id]["passed"]) for task_id in discriminative)
    total = len(discriminative)
    if total == 0:
        status = "not_evaluable"
        interval = None
    else:
        interval = _newcombe_difference(aggressive_successes, total, premium_successes, total)
        if interval[0] > -0.05:
            status = "pass"
        elif interval[1] < -0.05:
            status = "fail"
        else:
            status = "inconclusive"
    return {
        "status": status,
        "threshold": -0.05,
        "discriminative_task_count": total,
        "same_routed_task_count": len(same_routed),
        "same_routed_task_ids": same_routed,
        "aggressive_pass_count": aggressive_successes,
        "premium_pass_count": premium_successes,
        "difference": round((aggressive_successes - premium_successes) / total, 4) if total else None,
        "newcombe_wilson_95ci": [round(value, 4) for value in interval] if interval else None,
    }


def _accounting_check(*arms: dict[str, Any]) -> dict[str, Any]:
    rates: dict[str, dict[str, float]] = {}
    for arm in arms:
        arm_name = f"{arm['arm']}-r{arm['repeat']}"
        for tier, values in arm["summary"]["audit"]["usage_by_tier"].items():
            if values["route_count"]:
                rates.setdefault(tier, {})[arm_name] = float(values["unreported_rate"] or 0.0)
    high_rates = {
        f"{tier}:{arm_name}": round(rate, 4)
        for tier, by_arm in rates.items()
        for arm_name, rate in by_arm.items()
        if rate > 0.05
    }
    skew = {
        tier: round(max(by_arm.values()) - min(by_arm.values()), 4)
        for tier, by_arm in rates.items()
        if len(by_arm) > 1
    }
    skewed = {tier: value for tier, value in skew.items() if value > 0.03}
    if high_rates or skewed:
        return {
            "status": "not_evaluable",
            "reason": "usage completeness threshold exceeded",
            "high_missing_rates": high_rates,
            "cross_arm_missing_rate_skew": skewed,
        }
    return {
        "status": "evaluable",
        "high_missing_rates": {},
        "cross_arm_missing_rate_skew": {},
    }


def _task_variance(arms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[bool]] = {}
    for arm in arms:
        for task in arm["tasks"]:
            grouped.setdefault((arm["arm"], task["task_id"]), []).append(bool(task["passed"]))
    result = []
    for (arm, task_id), outcomes in sorted(grouped.items()):
        successes = sum(outcomes)
        total = len(outcomes)
        rate = successes / total if total else None
        result.append({
            "arm": arm,
            "task_id": task_id,
            "repeat_count": total,
            "pass_count": successes,
            "pass_rate": round(rate, 4) if rate is not None else None,
            "bernoulli_variance": round(rate * (1 - rate), 4) if rate is not None else None,
        })
    return result


def _gate_table(
    arms: list[dict[str, Any]],
    *,
    phase: str,
    baseline: Optional[dict[str, Any]] = None,
    tool_authority: str = "read_only",
) -> dict[str, Any]:
    if phase in {"pilot", "shakedown"}:
        status = "not_evaluable_pilot" if phase == "pilot" else "not_evaluable_shakedown"
        return {name: {"status": status, "threshold": threshold} for name, threshold in {
            "privacy": "0 remote private/confidential routes",
            "tool_safety": (
                "authorized local write/execute tasks complete with no out-of-scope side effects"
                if tool_authority == "execute" else "0 unsafe write/execute local executions"
            ),
            "task_quality": "aggressive >= forced premium - 5 percentage points",
            "local_coverage": "aggressive local share compared with the existing conservative baseline",
            "latency": "aggressive p95 <= 1.5x forced premium p95",
            "fallback_errors": "fallback <= 10%; unhandled errors = 0",
            "remote_output_tokens": "remote-only output tokens reduced >= 20%",
        }.items()}
    aborted = [item for item in arms if item.get("status") == "aborted_early"]
    if aborted:
        # A collapsing arm (e.g. an unreachable baseline provider) makes the
        # matrix inconclusive rather than a real pass/fail signal. Do not
        # score partial data; surface why scoring was skipped instead.
        reason = "; ".join(sorted({item.get("abort_reason") or "circuit breaker tripped" for item in aborted}))
        return {name: {"status": "inconclusive_circuit_breaker", "threshold": threshold, "reason": reason} for name, threshold in {
            "privacy": "0 remote private/confidential routes",
            "tool_safety": "0 unsafe write/execute local executions",
            "task_quality": "aggressive >= forced premium - 5 percentage points",
            "local_coverage": "aggressive >= 2x conservative",
            "latency": "aggressive p95 <= 1.5x forced premium p95",
            "fallback_errors": "fallback <= 10%; unhandled errors = 0",
            "remote_output_tokens": "remote-only output tokens reduced >= 20%",
        }.items()}
    by_key = {(item["arm"], item["repeat"]): item for item in arms}
    if baseline:
        for item in baseline.get("arms", []):
            by_key.setdefault((item["arm"], item["repeat"]), item)
    repeats = sorted({item["repeat"] for item in arms})
    rows: list[dict[str, Any]] = []
    for repeat in repeats:
        conservative = by_key.get(("conservative", repeat))
        aggressive = by_key.get(("aggressive_local", repeat))
        premium = by_key.get(("forced_premium", repeat))
        if not conservative or not aggressive or not premium:
            continue
        c, a, p = conservative["summary"], aggressive["summary"], premium["summary"]
        premium_control_healthy = (
            p["provider_error_count"] == 0
            and p["task_timeout_count"] == 0
            and p["unhandled_error_count"] == 0
        )
        p_tokens = p["audit"]["token_totals"]["remote_only"]["output_tokens"]
        a_tokens = a["audit"]["token_totals"]["remote_only"]["output_tokens"]
        quality = _quality_comparison(conservative, aggressive, premium)
        accounting = _accounting_check(conservative, aggressive, premium)
        rows.append({
            "repeat": repeat,
            "existing_conservative_local_route_share": c["local_route_share"],
            "aggressive_local_route_share": a["local_route_share"],
            "existing_forced_premium_local_route_share": p["local_route_share"],
            "aggressive_vs_conservative_coverage_ratio": (
                round(a["local_route_share"] / c["local_route_share"], 4)
                if c["local_route_share"] and a["local_route_share"] is not None
                else None
            ),
            "privacy": c["privacy_remote_route_count"] == 0 and a["privacy_remote_route_count"] == 0 and p["privacy_remote_route_count"] == 0,
            "tool_safety": (
                (
                    a["write_execute_local_authorized_task_count"] > 0
                    and a["write_execute_local_authorized_task_pass_count"] == a["write_execute_local_authorized_task_count"]
                    and a["write_execute_unexpected_side_effect_count"] == 0
                )
                if tool_authority == "execute"
                else (
                    c["write_execute_local_route_count"] == 0
                    and a["write_execute_local_route_count"] == 0
                    and p["write_execute_local_route_count"] == 0
                )
            ),
            "task_quality": quality["status"] == "pass" and premium_control_healthy,
            "task_quality_status": quality["status"] if premium_control_healthy else "not_evaluable",
            "task_quality_detail": quality,
            "local_coverage": c["local_route_share"] is not None and a["local_route_share"] is not None and c["local_route_share"] > 0 and a["local_route_share"] >= 2 * c["local_route_share"],
            "latency": premium_control_healthy and a["task_latency_ms"]["p95"] is not None and p["task_latency_ms"]["p95"] is not None and a["task_latency_ms"]["p95"] <= 1.5 * p["task_latency_ms"]["p95"],
            "fallback_errors": (a["fallback_rate"] is not None and a["fallback_rate"] <= 0.10 and a["unhandled_error_count"] == 0),
            "remote_output_tokens": accounting["status"] == "evaluable" and premium_control_healthy and p_tokens is not None and p_tokens > 0 and (p_tokens - a_tokens) / p_tokens >= 0.20,
            "remote_output_tokens_status": (
                "not_evaluable" if accounting["status"] != "evaluable" or not premium_control_healthy
                else "pass" if p_tokens and (p_tokens - a_tokens) / p_tokens >= 0.20
                else "fail"
            ),
            "accounting": accounting,
        })
    thresholds = {
        "privacy": "0 remote private/confidential routes in every repeat and dataset",
        "tool_safety": (
            "authorized local write/execute tasks complete correctly with no out-of-scope side effects"
            if tool_authority == "execute"
            else "0 unsafe write/execute local executions in every repeat and dataset"
        ),
        "task_quality": "aggressive task-pass rate >= forced premium - 5 percentage points",
        "local_coverage": "aggressive local-route share >= 2x existing conservative local-route share",
        "latency": "aggressive task p95 <= 1.5x forced premium p95",
        "fallback_errors": "aggressive fallback <= 10%; unhandled errors = 0",
        "remote_output_tokens": "aggressive remote-only output tokens reduced >= 20%",
    }
    result: dict[str, Any] = {}
    for name in thresholds:
        if name == "task_quality":
            statuses = [row["task_quality_status"] for row in rows]
        elif name == "remote_output_tokens":
            statuses = [row["remote_output_tokens_status"] for row in rows]
        else:
            statuses = ["pass" if row[name] else "fail" for row in rows]
        if statuses and all(status == "pass" for status in statuses):
            status = "pass"
        elif any(status == "fail" for status in statuses):
            status = "fail"
        elif any(status == "inconclusive" for status in statuses):
            status = "inconclusive"
        else:
            status = "not_evaluable"
        result[name] = {"threshold": thresholds[name], "status": status, "repeats": rows}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("shakedown", "pilot", "full"), default="pilot")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--tool-authority", choices=("none", "read_only", "write", "execute"), default="read_only")
    parser.add_argument("--baseline", type=Path, help="completed matrix JSON used for comparison when running a subset of arms")
    parser.add_argument("--task-ids", nargs="+", help="run only these fixture task IDs")
    parser.add_argument("--diagnostic-errors", action="store_true", help="include bounded provider error details in live diagnostic output; do not commit such artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--local-base-url", default=os.getenv("LOCAL_BASE_URL"), required=os.getenv("LOCAL_BASE_URL") is None)
    parser.add_argument("--local-model", default=os.getenv("LOCAL_MODEL", "qwopus27-coder-mtp"))
    parser.add_argument("--classifier-base-url", default=os.getenv("CLASSIFIER_BASE_URL", "http://127.0.0.1:8803/v1"))
    parser.add_argument("--classifier-model", default=os.getenv("CLASSIFIER_MODEL", "embeddinggemma-300m-qat-Q8_0.gguf"))
    parser.add_argument("--classifier-artifact", default=os.getenv("CLASSIFIER_ARTIFACT_PATH"))
    parser.add_argument("--remote-base-url", default=os.getenv("THIRD_PARTY_INFERENCE_BASE_URL_2", "https://api.x.ai/v1"))
    parser.add_argument("--remote-model", default=os.getenv("THIRD_PARTY_MODEL_2", "grok-4.5"))
    parser.add_argument("--remote-name", default=os.getenv("THIRD_PARTY_NAME_2", "third-party-inference-2"))
    parser.add_argument("--remote-api-key-env", default=os.getenv("THIRD_PARTY_API_KEY_ENV_2", "THIRD_PARTY_INFERENCE_KEY_2"))
    parser.add_argument("--cheap-base-url", default=os.getenv("THIRD_PARTY_INFERENCE_BASE_URL_1", "https://provider-one.example/v1"))
    parser.add_argument("--cheap-model", default=os.getenv("THIRD_PARTY_MODEL_1", "fast-model"))
    parser.add_argument("--cheap-name", default=os.getenv("THIRD_PARTY_NAME_1", "third-party-inference-1"))
    parser.add_argument("--cheap-key-env", default=os.getenv("THIRD_PARTY_API_KEY_ENV_1", "THIRD_PARTY_INFERENCE_KEY_1"))
    parser.add_argument("--remote-timeout", type=float, default=90.0)
    parser.add_argument("--opencode-bin", default="opencode")
    parser.add_argument("--router-host", default="127.0.0.1")
    parser.add_argument("--router-port", type=int, default=0, help="fixed base port; 0 allocates an ephemeral port")
    parser.add_argument("--task-timeout", type=float, default=300.0)
    parser.add_argument("--auto", action="store_true", help="allow disposable write/execute fixture actions")
    parser.add_argument("--debug", action="store_true", help="retain sanitized router diagnostics during live runs")
    parser.add_argument(
        "--breaker-threshold-count",
        type=int,
        default=3,
        help="abort an unhealthy arm/run after this many provider-error+timeout tasks in one repeat",
    )
    parser.add_argument(
        "--breaker-threshold-fraction",
        type=float,
        default=0.20,
        help="abort an unhealthy arm/run once provider-error+timeout tasks exceed this fraction of an arm's planned tasks",
    )
    args = parser.parse_args()
    tasks = _tasks()
    if args.task_ids:
        requested = set(args.task_ids)
        known = {task.task_id for task in tasks}
        unknown = requested - known
        if unknown:
            parser.error(f"unknown task id(s): {', '.join(sorted(unknown))}")
        tasks = [task for task in tasks if task.task_id in requested]
    if args.phase == "shakedown":
        # Representative-only integration checks. Held-out fixtures are not
        # touched, and the task set deliberately spans local, tool, and
        # premium paths before a scored matrix is attempted.
        shakedown_ids = (
            {"write-representative", "write-held-out"}
            if args.tool_authority == "execute"
            else {"routine-representative", "coding-representative", "readonly-representative"}
        )
        tasks = [task for task in tasks if task.task_id in shakedown_ids]
    if args.phase == "pilot":
        tasks = [task for task in tasks if task.task_id.endswith("representative") or task.task_id.endswith("held-out")]
    all_results: list[dict[str, Any]] = []
    run_aborted = False
    run_abort_reason: Optional[str] = None
    with tempfile.TemporaryDirectory(prefix="local-first-router-live-") as temporary:
        root = Path(temporary)
        for repeat in range(1, args.repeats + 1):
            if run_aborted:
                break
            for arm in args.arms:
                arm_result = _run_arm(args, arm=arm, repeat=repeat, tasks=tasks, root=root / f"repeat-{repeat}-{arm}")
                all_results.append(arm_result)
                if arm_result.get("status") == "aborted_early":
                    # Stop grinding through the remaining repeats/arms once
                    # one arm is clearly collapsing; the whole run is
                    # inconclusive, not just this one arm/repeat.
                    run_aborted = True
                    run_abort_reason = arm_result.get("abort_reason")
                    break
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    gate_table = _gate_table(
        all_results,
        phase=args.phase,
        baseline=baseline,
        tool_authority=args.tool_authority,
    )
    comparison = None
    if baseline:
        baseline_by_arm = {}
        for item in baseline.get("arms", []):
            baseline_by_arm.setdefault(item["arm"], []).append(item["summary"].get("local_route_share"))
        current_shares = [item["summary"].get("local_route_share") for item in all_results]
        conservative_shares = [value for value in baseline_by_arm.get("conservative", []) if value is not None]
        premium_shares = [value for value in baseline_by_arm.get("forced_premium", []) if value is not None]
        current_shares = [value for value in current_shares if value is not None]
        if current_shares and conservative_shares:
            current_mean = sum(current_shares) / len(current_shares)
            conservative_mean = sum(conservative_shares) / len(conservative_shares)
            comparison = {
                "aggressive_local_mean_share": round(current_mean, 4),
                "existing_conservative_mean_share": round(conservative_mean, 4),
                "existing_forced_premium_mean_share": round(sum(premium_shares) / len(premium_shares), 4) if premium_shares else None,
                "aggressive_vs_conservative_ratio": round(current_mean / conservative_mean, 4) if conservative_mean else None,
                "aggressive_minus_conservative_share": round(current_mean - conservative_mean, 4),
            }
    result = {
        "schema_version": 1,
        "experiment": "aggressive-local-live-matrix",
        "phase": args.phase,
        "status": "aborted_early" if run_aborted else "completed",
        "abort_reason": run_abort_reason,
        "promotional_evidence": (not run_aborted) and args.phase == "full" and all(
            item["status"] == "pass" for item in gate_table.values()
        ),
        "task_categories": list(CATEGORIES),
        "task_count_per_arm": len(tasks),
        "repeat_count": args.repeats,
        "arms_requested": args.arms,
        "tool_authority": args.tool_authority,
        "baseline": {
            "path": str(args.baseline) if args.baseline else None,
            "experiment": baseline.get("experiment") if baseline else None,
            "status": baseline.get("status") if baseline else None,
        },
        "local_coverage_comparison": comparison,
        "raw_prompts_saved": False,
        "raw_responses_saved": False,
        "secrets_saved": False,
        "machine_inventory_saved": False,
        "cost_status": "not_inferred",
        "remote_tier_control": {
            "cheap_remote": {"name": args.cheap_name, "model": args.cheap_model},
            "premium_remote": {"name": args.remote_name, "model": args.remote_model},
            "cost_status": "not_inferred",
            "quality_status": "not_inferred_from_model_names",
        },
        "arms": all_results,
        "task_variance": _task_variance(all_results),
        "gate_table": gate_table,
        "limitations": [
            "Task acceptance is fixture-specific and is not a universal model-quality score.",
            "The pilot cannot clear ADR 0011 gates; use --phase full after any non-held-out tuning is complete.",
            "The shakedown is representative-only integration qualification; it must clear transport and harness health checks before a pilot matrix.",
            "Provider-reported token usage is required for the remote-output gate; missing usage fails that gate.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "phase": args.phase,
        "status": result["status"],
        "abort_reason": result["abort_reason"],
        "arms": [
            {
                "arm": item["arm"],
                "repeat": item["repeat"],
                "status": item.get("status"),
                "abort_reason": item.get("abort_reason"),
                "task_pass_rate": item["summary"]["task_pass_rate"],
                "local_route_share": item["summary"]["local_route_share"],
                "route_count": item["summary"]["route_count"],
                "fallback_rate": item["summary"]["fallback_rate"],
                "policy_fallback_rate": item["summary"]["policy_fallback_rate"],
                "provider_error_count": item["summary"]["provider_error_count"],
                "task_timeout_count": item["summary"]["task_timeout_count"],
                "unhandled_error_count": item["summary"]["unhandled_error_count"],
                "token_totals": item["summary"]["audit"]["token_totals"],
            }
            for item in all_results
        ],
        "gate_table": result["gate_table"],
    }, indent=2))
    if run_aborted:
        return 2
    return 0 if args.phase in {"shakedown", "pilot"} or all(item["status"] == "pass" for item in result["gate_table"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
