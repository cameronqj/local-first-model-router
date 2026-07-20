"""FastAPI surface for the small OpenAI-compatible router."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from collections.abc import Iterator
from copy import deepcopy
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .audit import RouteUsage
from .backends import backend_status
from .catalog import ModelCatalog
from .errors import NoSafeBackendError, ProviderError, RoutingError, SensitivityDetectorError
from .metrics import usage_from_response
from .policy import (
    SessionSensitivityStore,
    ToolLoopAffinityStore,
    infer_sensitivity,
    resolve_tool_authority,
)
from .routing import Router

_TOOL_AUTHORITY_HEADER = "x-local-first-tool-authority"
_SESSION_HEADER = "x-local-first-session"
_KNOWN_MESSAGE_ROLES = {"system", "developer", "user", "assistant", "tool", "function"}

_LOGGER = logging.getLogger("local_first_model_router.request_shape")


def _session_source(body: dict[str, Any], session_header: Optional[str]) -> str:
    """Which channel (if any) a harness used to supply a session id."""

    if isinstance(session_header, str) and session_header:
        return "header"
    if isinstance(body.get("user"), str) and body.get("user"):
        return "user_field"
    router_options = body.get("router") if isinstance(body.get("router"), dict) else {}
    if isinstance(router_options.get("session_id"), str) and router_options.get("session_id"):
        return "router.session_id"
    return "none"


def _sanitized_message_role(value: Any) -> str:
    """Return only a bounded, protocol-known role for diagnostics."""

    return value if isinstance(value, str) and value in _KNOWN_MESSAGE_ROLES else "unknown"


def _message_shape(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Return request-shape metadata without retaining message content."""

    roles: dict[str, int] = {}
    content_types: dict[str, int] = {}
    tool_call_count = 0
    for message in messages:
        role = _sanitized_message_role(message.get("role"))
        roles[role] = roles.get(role, 0) + 1
        content_type = type(message.get("content")).__name__
        content_types[content_type] = content_types.get(content_type, 0) + 1
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            tool_call_count += len(calls)
    return {
        "message_roles": roles,
        "message_content_types": content_types,
        "message_tool_call_count": tool_call_count,
    }


def _tool_loop_continuation(messages: list[dict[str, Any]]) -> bool:
    """Detect assistant tool calls followed by one or more tool results."""

    saw_tool_call = False
    for message in messages:
        if message.get("role") == "assistant" and isinstance(message.get("tool_calls"), list) and message["tool_calls"]:
            saw_tool_call = True
        elif saw_tool_call and message.get("role") in {"tool", "function"}:
            return True
    return False


def _tool_loop_affinity_key(messages: list[dict[str, Any]]) -> Optional[str]:
    """Hash system/developer instructions and the first user turn only."""

    first_user = next((message for message in messages if message.get("role") == "user"), None)
    if first_user is None:
        return None
    prefix = {
        "system": [message.get("content", "") for message in messages if message.get("role") in {"system", "developer"}],
        "first_user": first_user.get("content", ""),
    }
    rendered = json.dumps(prefix, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _elapsed_ms(started: float) -> float:
    return round(max(0.0, (time.perf_counter() - started) * 1000), 2)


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


def _session_id(body: dict[str, Any], header_value: Optional[str]) -> Optional[str]:
    """Source an opaque session id used only to look up sticky sensitivity.

    Priority: an `X-Local-First-Session` header, then the OpenAI-compatible
    top-level `user` field, then `router.session_id`. The value is never
    logged, stored with message content, or written into the route audit; it
    is used solely as a key into the bounded `SessionSensitivityStore`. With
    none present there is no session to pin, and `unknown_sensitivity_mode`
    is the only remaining backstop for keyword-less traffic.
    """

    if isinstance(header_value, str) and header_value:
        return header_value
    user = body.get("user")
    if isinstance(user, str) and user:
        return user
    router_options = body.get("router") if isinstance(body.get("router"), dict) else {}
    session_id = router_options.get("session_id")
    if isinstance(session_id, str) and session_id:
        return session_id
    return None


def _declared_tool_authority(body: dict[str, Any]) -> str:
    """Infer the minimum authority implied by structured tool declarations.

    A harness header describes the authority it is willing to grant, while the
    request envelope describes what the model could invoke. A read-only grant
    must not downgrade a request that advertises write or execute tools.
    Names and descriptions are only a conservative safety signal; they never
    grant authority.
    """

    tools = body.get("tools")
    if not isinstance(tools, list):
        return "none"
    authority = "read_only"
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        rendered = " ".join(
            str(function.get(key, "")) for key in ("name", "description")
        ).lower()
        if any(marker in rendered for marker in ("execute", "shell", "bash", "command", "run_", "terminal")):
            return "execute"
        if any(marker in rendered for marker in ("write", "edit", "patch", "delete", "remove", "move")):
            authority = "write"
    return authority


class RouterService:
    def __init__(
        self,
        *,
        router: Router,
        catalog: Optional[ModelCatalog] = None,
        routing_model_alias: str = "local-first-router",
        ingress_token: Optional[str] = None,
        sensitivity_store: Optional[SessionSensitivityStore] = None,
        tool_loop_affinity_store: Optional[ToolLoopAffinityStore] = None,
    ) -> None:
        self.router = router
        self.catalog = catalog or ModelCatalog()
        self.routing_model_alias = routing_model_alias
        self.ingress_token = ingress_token
        self.sensitivity_store = sensitivity_store or SessionSensitivityStore()
        self.tool_loop_affinity_store = tool_loop_affinity_store or ToolLoopAffinityStore()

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
        session_header: Optional[str] = None,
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
        declared_tool_authority = _declared_tool_authority(body)
        authority_rank = {"none": 0, "read_only": 1, "write": 2, "execute": 3}
        if tool_authority != "none" and authority_rank[declared_tool_authority] > authority_rank[tool_authority]:
            tool_authority = declared_tool_authority

        # Per-request sensitivity is inferred (or explicitly declared) from
        # only this request's own text; a multi-turn session can state a
        # privacy phrase once and never repeat it in later, condensed turns.
        # Elevate to the highest sensitivity ever seen for this session so a
        # later benign-looking turn cannot egress a privacy-sensitive
        # conversation. See ADR 0014. Sensitivity is monotonic: it is only
        # ever elevated here, never downgraded.
        declared_sensitivity = router_options.get("sensitivity")
        declared_sensitivity = declared_sensitivity if isinstance(declared_sensitivity, str) else None
        request_sensitivity = infer_sensitivity(
            messages,
            declared_sensitivity,
            unknown_default=(
                "private" if self.router.policy.unknown_sensitivity_mode == "local_only" else "public"
            ),
            detector=self.router.sensitivity_detector,
        )
        session_id = _session_id(body, session_header)
        # Sanitized request-shape diagnostic: enough to see whether a harness
        # supplies a session id (and whether it is stable across turns), how the
        # message array is shaped, and what sensitivity a turn resolved to —
        # without recording any message content. Emitted at DEBUG (serve --debug).
        if _LOGGER.isEnabledFor(logging.DEBUG):
            shape = _message_shape(messages)
            _LOGGER.debug(
                "request_shape endpoint=%s session_source=%s session_fp=%s msgs=%d roles=%s inferred_sensitivity=%s body_keys=%s",
                endpoint_capability,
                _session_source(body, session_header),
                hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12] if session_id else "-",
                len(messages),
                ",".join(f"{role}:{count}" for role, count in sorted(shape["message_roles"].items())),
                request_sensitivity,
                ",".join(sorted(k for k in body.keys())),
            )
        effective_sensitivity = self.sensitivity_store.elevate(session_id, request_sensitivity)
        continuation = _tool_loop_continuation(messages)
        affinity_key = _tool_loop_affinity_key(messages)
        affinity_tier = self.tool_loop_affinity_store.get(affinity_key) if continuation else None

        plan = self.router.route(
            messages,
            requested_model=requested_model,
            requested_provider=requested_provider,
            explicit_sensitivity=effective_sensitivity,
            required_capabilities=required_capabilities,
            tool_authority=tool_authority,
            affinity_tier=affinity_tier,
        )
        if affinity_key and "tool_call" in required_capabilities:
            self.tool_loop_affinity_store.set(affinity_key, plan.selected_tier)
        forwarded = deepcopy(body)
        forwarded["model"] = plan.selected_model
        # Router controls are local extensions; do not send them to providers.
        forwarded.pop("router", None)
        forwarded.pop("provider", None)
        request_shape = {
            "endpoint": endpoint_capability,
            "stream": forwarded.get("stream") is True,
            "message_count": len(messages),
            "tool_count": len(forwarded.get("tools", [])) if isinstance(forwarded.get("tools"), list) else 0,
            "has_response_format": isinstance(forwarded.get("response_format"), dict),
            "tool_loop_continuation": continuation,
            "tool_loop_affinity": affinity_tier,
            "body_keys": sorted(str(key) for key in forwarded),
            **_message_shape(messages),
        }
        backend = next(backend for backend in self.router.backends if backend.name == plan.backend_name)
        stream_usage_requested = False
        if forwarded.get("stream") is True and endpoint_capability == "chat_completions":
            stream_usage_requested = backend.supports_stream_usage
            if stream_usage_requested:
                stream_options = forwarded.get("stream_options")
                stream_options = dict(stream_options) if isinstance(stream_options, dict) else {}
                stream_options["include_usage"] = True
                forwarded["stream_options"] = stream_options
        request_shape["stream_usage_requested"] = stream_usage_requested
        request_shape["stream_usage_supported"] = backend.supports_stream_usage
        started = time.perf_counter()
        try:
            if endpoint_capability == "responses":
                response = backend.responses_stream(forwarded) if forwarded.get("stream") is True else backend.responses(forwarded)
            else:
                response = backend.stream(forwarded) if forwarded.get("stream") is True else backend.complete(forwarded)
        except ProviderError as exc:
            self._record_usage(
                plan,
                usage=None,
                latency_ms=_elapsed_ms(started),
                completion_status="provider_error",
                error_type=type(exc).__name__,
                error_status_code=exc.status_code,
                error_operation=exc.operation,
                error_detail=exc.response_detail if self.router.audit.debug else None,
                request_shape=request_shape,
                streamed=forwarded.get("stream") is True,
            )
            if self.router.audit.debug and exc.response_detail:
                _LOGGER.error(
                    "provider_error backend=%s status=%s operation=%s detail=%s",
                    exc.backend,
                    exc.status_code,
                    exc.operation,
                    exc.response_detail,
                )
            raise
        if forwarded.get("stream") is True:
            response = self._record_stream_usage(response, plan, started, request_shape=request_shape)
        else:
            self._record_usage(plan, usage_from_response(response), latency_ms=_elapsed_ms(started))
        return response, plan

    def _record_usage(
        self,
        plan: Any,
        usage: Any,
        *,
        latency_ms: float,
        ttft_ms: Optional[float] = None,
        completion_status: str = "completed",
        error_type: Optional[str] = None,
        error_status_code: Optional[int] = None,
        error_operation: Optional[str] = None,
        error_detail: Optional[str] = None,
        request_shape: Optional[dict[str, Any]] = None,
        streamed: bool = False,
    ) -> None:
        self.router.audit.record_usage(
            RouteUsage(
                trace_id=plan.trace_id,
                selected_tier=plan.selected_tier,
                selected_model=plan.selected_model,
                usage=usage,
                accounting_status="reported" if usage is not None else "unreported",
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                completion_status=completion_status,
                error_type=error_type,
                error_status_code=error_status_code,
                error_operation=error_operation,
                error_detail=error_detail,
                request_shape=request_shape,
                streamed=streamed,
            )
        )

    def _record_stream_usage(
        self,
        response: Iterator[bytes],
        plan: Any,
        started: float,
        *,
        request_shape: dict[str, Any],
    ) -> Iterator[bytes]:
        recorded = False
        first_chunk_at: Optional[float] = None
        usage = None
        error_type: Optional[str] = None
        pending = ""
        usage_objects_seen = 0
        usage_objects_parsed = 0
        terminal_seen = False
        terminal_tail: list[bytes] = []
        try:
            for chunk in response:
                if first_chunk_at is None and chunk:
                    first_chunk_at = time.perf_counter()
                if not recorded:
                    pending += chunk.decode("utf-8", errors="replace")
                    lines = pending.splitlines(keepends=True)
                    pending = ""
                    if lines and not lines[-1].endswith(("\n", "\r")):
                        pending = lines.pop()
                    terminal_in_chunk = any(
                        '"finish_reason"' in line or line.strip() == "data: [DONE]"
                        for line in lines
                    )
                    for line in lines:
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            continue
                        try:
                            parsed = json.loads(payload)
                            if isinstance(parsed, dict) and (
                                isinstance(parsed.get("usage"), dict)
                                or isinstance(parsed.get("normalizedUsage"), dict)
                            ):
                                usage_objects_seen += 1
                            usage = usage_from_response(parsed)
                        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                            continue
                        if usage is not None:
                            usage_objects_parsed += 1
                            recorded = True
                            break
                    terminal_seen = terminal_seen or terminal_in_chunk
                # Parse before yielding: a downstream client may stop reading
                # immediately after the final usage-bearing chunk.
                if terminal_seen:
                    terminal_tail.append(chunk)
                else:
                    yield chunk
            if not recorded and pending.startswith("data:"):
                payload = pending[5:].strip()
                if payload != "[DONE]":
                    try:
                        parsed = json.loads(payload)
                        if isinstance(parsed, dict) and (
                            isinstance(parsed.get("usage"), dict)
                            or isinstance(parsed.get("normalizedUsage"), dict)
                        ):
                            usage_objects_seen += 1
                        usage = usage_from_response(parsed)
                        if usage is not None:
                            usage_objects_parsed += 1
                    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                        usage = None
            # Some OpenAI-compatible gateways emit normalized usage in an
            # inference-cost event after [DONE]. Drain the provider stream
            # before releasing terminal chunks so a downstream client cannot
            # close the stream before that provider metadata is observed.
            for chunk in terminal_tail:
                yield chunk
        except Exception as exc:
            error_type = type(exc).__name__
            raise
        finally:
            request_shape["stream_usage_objects_seen"] = usage_objects_seen
            request_shape["stream_usage_objects_parsed"] = usage_objects_parsed
            self._record_usage(
                plan,
                usage,
                latency_ms=_elapsed_ms(started),
                ttft_ms=((first_chunk_at - started) * 1000 if first_chunk_at is not None else None),
                completion_status="provider_error" if error_type else "completed",
                error_type=error_type,
                request_shape=request_shape,
                streamed=True,
            )

    def complete(
        self,
        body: dict[str, Any],
        *,
        tool_authority_header: Optional[str] = None,
        session_header: Optional[str] = None,
    ) -> tuple[Any, Any]:
        return self._route(
            body,
            body.get("messages"),
            endpoint_capability="chat_completions",
            tool_authority_header=tool_authority_header,
            session_header=session_header,
        )

    def responses(
        self,
        body: dict[str, Any],
        *,
        tool_authority_header: Optional[str] = None,
        session_header: Optional[str] = None,
    ) -> tuple[Any, Any]:
        return self._route(
            body,
            self._responses_messages(body),
            endpoint_capability="responses",
            tool_authority_header=tool_authority_header,
            session_header=session_header,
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
                session_header=request.headers.get(_SESSION_HEADER),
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
        except SensitivityDetectorError as exc:
            raise HTTPException(status_code=503, detail={"type": exc.reason_code, "message": str(exc)}) from exc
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
                session_header=request.headers.get(_SESSION_HEADER),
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
        except SensitivityDetectorError as exc:
            raise HTTPException(status_code=503, detail={"type": exc.reason_code, "message": str(exc)}) from exc
        except RoutingError as exc:
            raise HTTPException(status_code=400, detail={"type": exc.reason_code, "message": str(exc)}) from exc

    return app
