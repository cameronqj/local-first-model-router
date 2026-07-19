"""CLI for serving the router and running an offline behavior demo."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import uvicorn

from .api import create_app
from .backends import LlamaCppBackend, OpenAICompatibleBackend
from .catalog import CapabilityInfo, ModelRecord
from .classifier import FakeClassifier, RoutingDecision
from .config import build_service
from .policy import RouterPolicy
from .routing import Router


def _demo_backend(name: str, tier: str, model_id: str) -> Any:
    return ModelRecord(
        id=model_id,
        source=name,
        status="loaded",
        capabilities={
            "structured_output": CapabilityInfo(declared=True),
            "tool_call": CapabilityInfo(declared=True),
            "long_context": CapabilityInfo(declared=True),
        },
    )


def demo() -> None:
    local = LlamaCppBackend(base_url="http://demo.local/v1", models=[_demo_backend("local", "local", "local-model")])
    remote = OpenAICompatibleBackend(
        name="premium-demo", tier="premium_remote", base_url="http://demo.remote/v1",
        models=[_demo_backend("remote", "premium_remote", "planner-model")], enabled=True,
    )
    classifier = FakeClassifier(
        RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="offline demo",
        )
    )
    router = Router(backends=[local, remote], classifier=classifier, policy=RouterPolicy(allow_remote=True))
    for messages in ([{"role": "user", "content": "What is 2 + 2?"}], [{"role": "user", "content": "Plan an architecture for a router."}]):
        try:
            plan = router.route(messages)
            print(json.dumps(plan.model_dump(), indent=2))
        except Exception as exc:  # demo should show safe failure rather than crash mysteriously
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-first-model-router")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="run the offline deterministic routing demo")
    serve = subparsers.add_parser("serve", help="serve the OpenAI-compatible API")
    serve.add_argument("--host", default=os.getenv("ROUTER_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.getenv("ROUTER_PORT", "9000")))
    serve.add_argument(
        "--config",
        default=os.getenv("ROUTER_CONFIG"),
        help="secret-free JSON runtime config; credentials are referenced by environment variable name",
    )
    serve.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    serve.add_argument("--audit-log-path", help="sanitized JSONL route log path; use an empty config value to disable")
    serve.add_argument("--debug", action="store_true", help="enable additional sanitized diagnostic logging")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "demo":
        demo()
        return
    service = build_service(
        args.config,
        log_level=args.log_level,
        audit_log_path=args.audit_log_path,
        debug=True if args.debug else None,
    )
    uvicorn.run(create_app(service), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
