"""CLI for serving the router and running an offline behavior demo."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import uvicorn

from .api import RouterService, create_app
from .backends import LlamaCppBackend, OpenAICompatibleBackend
from .catalog import CapabilityInfo, ModelCatalog, ModelRecord
from .classifier import FakeClassifier, LocalClassifier, RoutingDecision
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
    serve.add_argument("--local-base-url", default=os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1"))
    serve.add_argument("--local-model", default=os.getenv("LOCAL_MODEL", "Qwen/Qwen3-0.6B-GGUF:Q8_0"))
    serve.add_argument("--classifier-base-url", default=os.getenv("CLASSIFIER_BASE_URL", "http://127.0.0.1:8080/v1"))
    serve.add_argument("--classifier-model", default=os.getenv("CLASSIFIER_MODEL", "Qwen/Qwen3-0.6B-GGUF:Q8_0"))
    serve.add_argument("--remote-base-url", default=os.getenv("REMOTE_BASE_URL"))
    serve.add_argument("--remote-model", default=os.getenv("REMOTE_MODEL", ""))
    serve.add_argument("--allow-remote", action="store_true", default=os.getenv("ALLOW_REMOTE", "0") == "1")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "demo":
        demo()
        return
    if not args.remote_base_url:
        from .errors import NoSafeBackendError
        raise NoSafeBackendError("serve requires --remote-base-url for configured remote fallback") if args.allow_remote else None
    local_model = _demo_backend("llama.cpp", "local", args.local_model)
    local = LlamaCppBackend(base_url=args.local_base_url, models=[local_model])
    remote = OpenAICompatibleBackend(
        name="remote", tier="cheap_remote", base_url=args.remote_base_url or "", models=[], enabled=args.allow_remote
    )
    router = Router(
        backends=[local, remote],
        classifier=LocalClassifier(base_url=args.classifier_base_url, model=args.classifier_model),
        policy=RouterPolicy(allow_remote=args.allow_remote),
    )
    catalog = ModelCatalog()
    catalog.replace([local_model])
    uvicorn.run(create_app(RouterService(router=router, catalog=catalog)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
