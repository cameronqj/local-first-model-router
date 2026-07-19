#!/usr/bin/env python3
"""Fail if tracked evaluation artifacts contain raw request or response data."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

FORBIDDEN_KEYS = {
    "prompt",
    "messages",
    "response",
    "raw_prompt",
    "raw_response",
    "raw_event_stream",
    "tool_arguments",
    "secret",
    "api_key",
    "authorization",
}


def _walk(value: Any, path: str = "$") -> list[str]:
    violations: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in FORBIDDEN_KEYS:
                violations.append(f"{path}.{key}")
            violations.extend(_walk(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            violations.extend(_walk(child, f"{path}[{index}]"))
    return violations


def tracked_json_artifacts(repo_root: Path) -> list[Path]:
    completed = subprocess.run(
        ["git", "ls-files", "--", "eval/results/*.json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [repo_root / line for line in completed.stdout.splitlines() if line]


def check_tracked_artifacts(repo_root: Path) -> list[str]:
    violations: list[str] = []
    for path in tracked_json_artifacts(repo_root):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            violations.append(f"{path}: invalid JSON ({exc})")
            continue
        violations.extend(f"{path}: {item}" for item in _walk(value))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=Path(__file__).parents[1])
    args = parser.parse_args()
    violations = check_tracked_artifacts(args.repo.resolve())
    if violations:
        print("\n".join(violations))
        return 1
    print("tracked evaluation artifacts passed redaction check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
