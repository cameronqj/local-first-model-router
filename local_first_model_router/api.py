"""FastAPI surface for the small OpenAI-compatible router."""

from __future__ import annotations

import hmac
import json
from collections.abc import Iterator
from copy import deepcopy
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .audit import RouteUsage
from .backends import backend_status
from .catalog import ModelCatalog
from .errors import NoSafeBackendError, ProviderError, RoutingError
from .metrics import usage_from_response
from .policy import resolve_tool_authority
from .routing import Router

_TOOL_AUTHORITY_HEADER = "x-local-first-tool-authority"


def _has_image_content(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        if any(
            isinstance(part, dict)
            and part.get("type") in {"image", "image_url", "input_image"}
            for part in content
        ):
            return True
    return False


def _has_response_image(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("type") in {"image", "image_url", "input_image"}:
            return True
        return any(_has_response_image(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_response_image(child) for child in value)
    return False


def _request_capabilities(
    body: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    endpoint_capability: str,
) -> list[str]:
    """Parse structured API fields into capability requirements.

    Text such as "call a function" is intentionally not treated as a tool
    requirement. The request envelope is the authoritative signal.
    """

    router_options = body.get("router") if isinstance(body.get("router"), dict) else {}
    raw = router_options.get("required_capabilities", [])
    capabilities = [item for item in raw if isinstance(item, str) and item]
    if endpoint_capability == "responses":
        capabilities.append("responses")
    if isinstance(body.get("tools"), list) and body["tools"]:
        capabilities.append("tool_call")
    if isinstance(body.get("response_format"), dict) and body["response_format"]:
        capabilities.append("structured_output")
    if endpoint_capability == "responses":
        text = body.get("text")
        if isinstance(text, dict) and isinstance(text.get("format"), dict):
            capabilities.append("structured_output")
    if _has_image_content(messages) or (
        endpoint_capability == "responses" and _has_response_image(body.get("input"))
    ):
        capabilities.append("vision")
    return sorted(set(capabilities))


class RouterService:
    def __init__(
        self,
        *,
        router: Router,
        catalog: Optional[ModelCatalog] = None,
        routing_model_alias: str = "local-first-router",
        ingress_token: Optional[str] = None,
    ) -> None:
        self.router = router
        self.catalog = catalog or ModelCatalog()
        self.routing_model_alias = routing_model_alias
        self.ingress_token = ingress_token

    def models(self) -> dict[str, Any]:
        data = [
            {"id": record.id, "object": "model", "owned_by": record.source, **record.model_dump(exclude={"id", "source"})}
            for record in self.catalog.list()
        ]
        if not any(record["id"] == self.routing_model_alias for record in data):
            data.append({"id": self.routing_model_alias, "object": "model", "owned_by": "local-first-model-router"})
        return {
            "object": "list",
            "data": data,
        }

    def health(self) -> dict[str, Any]:
        statuses = [backend_status(backend) for backend in self.router.backends]
        return {"status": "ok" if any(item["healthy"] for item in statuses) else "degraded", "backends": statuses}

    @staticmethod
    def _response_content(content: Any) -> Any:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, str):
                    parts.append({"text": part})
                elif isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append({"text": text})
            return parts
        return str(content) if content is not None else ""

    @classmethod
    def _responses_messages(cls, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Build a routing-only message view of a Responses request."""

        messages: list[dict[str, Any]] = []
        input_value = body.get("input")
        if isinstance(input_value, str):
            messages.append({"role": "user", "content": input_value})
        elif isinstance(input_value, dict):
            role = input_value.get("role", "user")
            messages.append({
                "role": role if role in {"user", "tool", "system", "assistant"} else "user",
                "content": cls._response_content(input_value.get("content", input_value.get("text", ""))),
            })
        elif isinstance(input_value, list):
            for item in input_value:
                if isinstance(item, str):
                    messages.append({"role": "user", "content": item})
                elif isinstance(item, dict):
                    item_type = item.get("type")
                    if item_type == "function_call_output":
                        messages.append({"role": "tool", "content": cls._response_content(item.get("output", ""))})
                    elif item.get("role") or item_type in {"message", "input_text", "input_image"}:
                        role = item.get("role", "user")
                        content = item.get("content", item.get("text", ""))
                        messages.append({
                            "role": role if role in {"user", "tool", "system", "assistant"} else "user",
                            "content": cls._response_content(content),
                        })
        if not messages and isinstance(body.get("instructions"), str):
            messages.append({"role": "user", "content": body["instructions"]})
        return messages

    def _route(
        self,
        body: dict[str, Any],
        messages: list[dict[str, Any]],
        *,
        endpoint_capability: str,
        tool_authority_header: Optional[str] = None,
    ) -> tuple[Any, Any]:
        if not isinstance(messages, list) or not messages:
            raise RoutingError("messages must be a non-empty list")
        requested_model = body.get("model") if isinstance(body.get("model"), str) else None
        if requested_model == self.routing_model_alias:
            requested_model = None
        router_options = body.get("router") if isinstance(body.get("router"), dict) else {}
        requested_provider = body.get("provider") if isinstance(body.get("provider"), str) else router_options.get("provider")
        required_capabilities = _request_capabilities(
            body,
            messages,
            endpoint_capability=endpoint_capability,
        )
        router_options = body.get("router") if isinstance(body.get("router"), dict) else {}
        tool_authority = resolve_tool_authority(
            router_options.get("tool_authority"),
            tool_authority_header,
            trust_header=self.router.policy.trust_tool_authority_header,
        )
        plan = self.router.route(
            messages,
            requested_model=requested_model,
            requested_provider=requested_provider,
            explicit_sensitivity=router_options.get("sensitivity"),
            required_capabilities=required_capabilities,
            tool_authority=tool_authority,
        )
        forwarded = deepcopy(body)
        forwarded["model"] = plan.selected_model
        # Router controls are local extensions; do not send them to providers.
        forwarded.pop("router", None)
        forwarded.pop("provider", None)
        backend = next(backend for backend in self.router.backends if backend.name == plan.backend_name)
        if endpoint_capability == "responses":
            response = backend.responses_stream(forwarded) if forwarded.get("stream") is True else backend.responses(forwarded)
        else:
            response = backend.stream(forwarded) if forwarded.get("stream") is True else backend.complete(forwarded)
        if forwarded.get("stream") is True:
            response = self._record_stream_usage(response, plan)
        else:
            usage = usage_from_response(response)
            if usage is not None:
                self.router.audit.record_usage(
                    RouteUsage(
                        trace_id=plan.trace_id,
                        selected_tier=plan.selected_tier,
                        selected_model=plan.selected_model,
                        usage=usage,
                    )
                )
        return response, plan

    def _record_stream_usage(self, response: Iterator[bytes], plan: Any) -> Iterator[bytes]:
        recorded = False
        for chunk in response:
            yield chunk
            if recorded:
                continue
            try:
                for line in chunk.decode("utf-8", errors="replace").splitlines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        continue
                    usage = usage_from_response(json.loads(payload))
                    if usage is not None:
                        self.router.audit.record_usage(
                            RouteUsage(
                                trace_id=plan.trace_id,
                                selected_tier=plan.selected_tier,
                                selected_model=plan.selected_model,
                                usage=usage,
                                streamed=True,
                            )
                        )
                        recorded = True
                        break
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                continue

    def complete(self, body: dict[str, Any], *, tool_authority_header: Optional[str] = None) -> tuple[Any, Any]:
        return self._route(
            body,
            body.get("messages"),
            endpoint_capability="chat_completions",
            tool_authority_header=tool_authority_header,
        )

    def responses(self, body: dict[str, Any], *, tool_authority_header: Optional[str] = None) -> tuple[Any, Any]:
        return self._route(
            body,
            self._responses_messages(body),
            endpoint_capability="responses",
            tool_authority_header=tool_authority_header,
        )


def create_app(service: RouterService) -> FastAPI:
    app = FastAPI(title="local-first-model-router", version="0.1.0")

    def require_ingress_auth(request: Request) -> None:
        """Optionally protect provider-backed routes with a bearer token."""

        if not service.ingress_token:
            return
        authorization = request.headers.get("authorization", "")
        scheme, _, supplied = authorization.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(supplied, service.ingress_token):
            raise HTTPException(
                status_code=401,
                detail={"type": "authentication_error", "message": "valid bearer token required"},
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return service.health()

    @app.get("/v1/models")
    def models(request: Request) -> dict[str, Any]:
        require_ingress_auth(request)
        return service.models()

    @app.get("/diagnostics/routing")
    def diagnostics(request: Request) -> dict[str, Any]:
        require_ingress_auth(request)
        return service.router.audit.diagnostics()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        try:
            require_ingress_auth(request)
            body = await request.json()
            response, plan = service.complete(
                body,
                tool_authority_header=request.headers.get(_TOOL_AUTHORITY_HEADER),
            )
            if body.get("stream") is True:
                return StreamingResponse(
                    response,
                    media_type="text/event-stream",
                    headers={
                        "cache-control": "no-cache",
                        "x-local-first-trace-id": plan.trace_id,
                        "x-local-first-route-reason": plan.reason_code,
                    },
                )
            return JSONResponse(
                response,
                headers={"x-local-first-trace-id": plan.trace_id, "x-local-first-route-reason": plan.reason_code},
            )
        except NoSafeBackendError as exc:
            raise HTTPException(
                status_code=503,
                detail={"type": exc.reason_code, "message": str(exc), **exc.details},
            ) from exc
        except ProviderError as exc:
            raise HTTPException(
                status_code=502,
                detail={"type": "provider_error", "backend": exc.backend, "message": str(exc)},
            ) from exc
        except RoutingError as exc:
            raise HTTPException(status_code=400, detail={"type": exc.reason_code, "message": str(exc)}) from exc

    @app.post("/v1/responses")
    async def responses(request: Request) -> JSONResponse:
        try:
            require_ingress_auth(request)
            body = await request.json()
            response, plan = service.responses(
                body,
                tool_authority_header=request.headers.get(_TOOL_AUTHORITY_HEADER),
            )
            if body.get("stream") is True:
                return StreamingResponse(
                    response,
                    media_type="text/event-stream",
                    headers={
                        "cache-control": "no-cache",
                        "x-local-first-trace-id": plan.trace_id,
                        "x-local-first-route-reason": plan.reason_code,
                    },
                )
            return JSONResponse(
                response,
                headers={"x-local-first-trace-id": plan.trace_id, "x-local-first-route-reason": plan.reason_code},
            )
        except NoSafeBackendError as exc:
            raise HTTPException(
                status_code=503,
                detail={"type": exc.reason_code, "message": str(exc), **exc.details},
            ) from exc
        except ProviderError as exc:
            raise HTTPException(
                status_code=502,
                detail={"type": "provider_error", "backend": exc.backend, "message": str(exc)},
            ) from exc
        except RoutingError as exc:
            raise HTTPException(status_code=400, detail={"type": exc.reason_code, "message": str(exc)}) from exc

    return app
