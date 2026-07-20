import json
import time

import httpx
from fastapi.testclient import TestClient

from local_first_model_router.api import (
    RouterService,
    _declared_tool_authority,
    _request_capabilities,
    _sanitized_message_role,
    create_app,
)
from local_first_model_router.backends import OpenAICompatibleBackend
from local_first_model_router.catalog import ModelCatalog
from local_first_model_router.classifier import FakeClassifier, RoutingDecision
from local_first_model_router.policy import RouterPolicy
from local_first_model_router.routing import Router


def test_tool_loop_continuation_keeps_originating_tier(local_backend, remote_backend, remote_model):
    cheap_backend = OpenAICompatibleBackend(
        name="cheap",
        tier="cheap_remote",
        base_url="http://cheap/v1",
        models=[remote_model.model_copy(update={"id": "cheap-model"})],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "loop",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            request=request,
        )

    for backend in (local_backend, cheap_backend, remote_backend):
        backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend, cheap_backend, remote_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="test",
        )),
        policy=RouterPolicy(
            allow_remote=True,
            profile="aggressive_local",
            max_local_tool_authority="execute",
            trust_tool_authority_header=True,
            fallback_tiers={"local": ("cheap_remote",), "cheap_remote": ("premium_remote",), "premium_remote": ()},
        ),
    )
    service = RouterService(router=router)
    first = {
        "model": "local-first-router",
        "tools": [{"type": "function", "function": {"name": "run_command"}}],
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Call a function to inspect the repository."},
        ],
    }
    _, first_plan = service.complete(first, tool_authority_header="execute")
    assert first_plan.selected_tier == "local"

    continuation = {
        **first,
        "messages": [
            *first["messages"],
            {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "run_command", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call-1", "content": "Plan the migration next."},
        ],
    }
    _, continuation_plan = service.complete(continuation, tool_authority_header="execute")
    assert continuation_plan.selected_tier == "local"
    assert continuation_plan.reason_code == "tool_loop_affinity"


def test_openai_request_and_response_pass_through(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "choices": [{"message": {"content": "4"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    catalog = ModelCatalog()
    catalog.replace(local_backend.models)
    service = RouterService(router=router, catalog=catalog)
    client = TestClient(create_app(service))
    response = client.post("/v1/chat/completions", json={"model": "local-model", "messages": [{"role": "user", "content": "2+2"}]})
    assert response.status_code == 200
    assert response.json()["id"] == "chatcmpl-test"
    assert response.headers["x-local-first-trace-id"].startswith("route-")
    usage_event = client.get("/diagnostics/routing").json()["usage_events"][0]
    assert usage_event["usage"]["total_tokens"] == 7
    assert usage_event["accounting_status"] == "reported"
    assert usage_event["cost_status"] == "not_inferred"
    assert usage_event["latency_ms"] >= 0
    models = client.get("/v1/models").json()["data"]
    assert models[0]["id"] == "local-model"
    assert models[-1]["id"] == "local-first-router"


def test_responses_request_and_response_pass_through(remote_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert body["model"] == "remote-model"
        assert "router" not in body
        assert "provider" not in body
        return httpx.Response(200, json={"id": "resp-test", "object": "response", "output": []})

    remote_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[remote_backend],
        policy=RouterPolicy(allow_remote=True),
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="premium_remote", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    client = TestClient(create_app(service))
    response = client.post(
        "/v1/responses",
        json={
            "model": "local-first-router",
            "input": "Answer with exactly FOUR.",
            "router": {"provider": "remote"},
        },
    )
    assert response.status_code == 200
    assert response.json()["id"] == "resp-test"
    assert response.headers["x-local-first-trace-id"].startswith("route-")


def test_capabilities_come_from_request_envelope_not_prose():
    messages = [{"role": "user", "content": "Call a function and return JSON with an image."}]
    assert _request_capabilities({"messages": messages}, messages, endpoint_capability="chat_completions") == []
    assert _request_capabilities(
        {
            "tools": [{"type": "function"}],
            "response_format": {"type": "json_object"},
        },
        messages,
        endpoint_capability="chat_completions",
    ) == ["structured_output", "tool_call"]
    image_messages = [{"role": "user", "content": [{"type": "input_image", "image_url": "redacted"}]}]
    assert _request_capabilities({}, image_messages, endpoint_capability="chat_completions") == ["vision"]
    assert _request_capabilities(
        {"input": [{"type": "input_image", "image_url": "redacted"}]},
        [{"role": "user", "content": "image"}],
        endpoint_capability="responses",
    ) == ["responses", "vision"]


def test_declared_tool_authority_escalates_write_and_execute_tools():
    assert _declared_tool_authority({"tools": [{"type": "function", "function": {"name": "read_file"}}]}) == "read_only"
    assert _declared_tool_authority({"tools": [{"type": "function", "function": {"name": "write_file"}}]}) == "write"
    assert _declared_tool_authority({"tools": [{"type": "function", "function": {"name": "run_command"}}]}) == "execute"


def test_debug_message_role_diagnostic_collapses_untrusted_roles():
    assert _sanitized_message_role("user") == "user"
    assert _sanitized_message_role("developer") == "developer"
    assert _sanitized_message_role("secret\nnot-content") == "unknown"
    assert _sanitized_message_role({"role": "secret"}) == "unknown"


def test_responses_request_does_not_use_backend_without_responses_capability(local_backend):
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    response = TestClient(create_app(RouterService(router=router))).post(
        "/v1/responses", json={"model": "local-first-router", "input": "hello"}
    )
    assert response.status_code == 503
    assert response.json()["detail"]["required_capabilities"] == ["responses"]


def test_provider_error_is_distinct_from_routing_error(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream failed"})

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    response = TestClient(create_app(service)).post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}]}
    )
    assert response.status_code == 502
    assert response.json()["detail"]["type"] == "provider_error"
    usage_event = service.router.audit.usage_events[0]
    assert usage_event.accounting_status == "unreported"
    assert usage_event.completion_status == "provider_error"
    assert usage_event.error_type == "ProviderError"
    assert usage_event.error_status_code == 500
    assert usage_event.error_operation == "chat/completions"
    assert usage_event.request_shape["stream"] is False
    assert usage_event.latency_ms >= 0


def test_router_alias_does_not_bypass_routing(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "alias", "choices": [{"message": {"content": "local"}}]})

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router, routing_model_alias="local-first-router")
    response = TestClient(create_app(service)).post(
        "/v1/chat/completions",
        json={"model": "local-first-router", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "local"


def test_openai_stream_is_passed_through(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["stream_options"]["include_usage"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                b'data: {"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    response = TestClient(create_app(service)).post(
        "/v1/chat/completions",
        json={"model": "local-first-router", "messages": [{"role": "user", "content": "hello"}], "stream": True},
    )
    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert response.headers["x-local-first-trace-id"].startswith("route-")
    assert len(service.router.audit.usage_events) == 1
    assert service.router.audit.usage_events[0].usage.total_tokens == 4
    assert service.router.audit.usage_events[0].ttft_ms >= 0
    assert service.router.audit.usage_events[0].latency_ms >= service.router.audit.usage_events[0].ttft_ms


def test_stream_usage_parser_handles_fragmented_final_chunk(local_backend):
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    plan = service.router.route(
        [{"role": "user", "content": "hello"}],
        requested_model=None,
        explicit_sensitivity="public",
    )
    chunks = iter([
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n',
        b'\ndata: {"usage":{"prompt_tokens":7,"completion_tokens":2,',
        b'"total_tokens":9}}\n\ndata: [DONE]\n\n',
    ])
    list(service._record_stream_usage(chunks, plan, time.perf_counter(), request_shape={}))
    assert service.router.audit.usage_events[0].usage.total_tokens == 9


def test_stream_usage_is_recorded_before_downstream_stops_at_final_chunk(local_backend):
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    plan = service.router.route(
        [{"role": "user", "content": "hello"}],
        requested_model=None,
        explicit_sensitivity="public",
    )
    stream = service._record_stream_usage(
        iter([b'data: {"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\n']),
        plan,
        time.perf_counter(),
        request_shape={},
    )
    next(stream)
    stream.close()
    assert service.router.audit.usage_events[0].usage.total_tokens == 3


def test_stream_usage_drains_post_done_provider_metadata(local_backend):
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    plan = service.router.route(
        [{"role": "user", "content": "hello"}],
        requested_model=None,
        explicit_sensitivity="public",
    )
    stream = service._record_stream_usage(
        iter([
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
            b'data: {"x-opencode-type":"inference-cost","normalizedUsage":{"inputTokens":4,"outputTokens":2}}\n\n',
        ]),
        plan,
        time.perf_counter(),
        request_shape={},
    )
    assert next(stream).startswith(b"data:")
    assert next(stream).startswith(b"data:")
    stream.close()
    usage = service.router.audit.usage_events[0].usage
    assert usage is not None and usage.input_tokens == 4 and usage.output_tokens == 2


def test_stream_usage_opt_out_does_not_inject_option(local_backend):
    local_backend.supports_stream_usage = False

    def handler(request: httpx.Request) -> httpx.Response:
        assert "stream_options" not in json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
        )

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    response = TestClient(create_app(service)).post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )
    assert response.status_code == 200
    assert service.router.audit.usage_events[0].request_shape["stream_usage_requested"] is False


def test_success_without_provider_usage_is_explicitly_unreported(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "no-usage", "choices": [{"message": {"content": "ok"}}]})

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    service = RouterService(router=router)
    response = TestClient(create_app(service)).post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}]}
    )
    assert response.status_code == 200
    usage_event = service.router.audit.usage_events[0]
    assert usage_event.usage is None
    assert usage_event.accounting_status == "unreported"
    assert usage_event.cost_status == "not_inferred"


def test_ingress_bearer_token_protects_provider_routes(local_backend):
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    client = TestClient(create_app(RouterService(router=router, ingress_token="test-token")))
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer test-token"}).status_code == 200


def test_stream_provider_error_is_returned_as_bad_gateway(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream unavailable"})

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    response = TestClient(create_app(RouterService(router=router))).post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )
    assert response.status_code == 502
    assert response.json()["detail"]["type"] == "provider_error"


def test_empty_assistant_content_is_not_reported_as_success(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "empty", "choices": [{"message": {"content": ""}}]})

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="routine", complexity="low", required_capabilities=[], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="routine",
        )),
    )
    response = TestClient(create_app(RouterService(router=router))).post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}]}
    )
    assert response.status_code == 502
    assert response.json()["detail"]["message"] == "backend returned empty assistant content"


def test_no_safe_backend_exposes_sanitized_rejection_details(local_backend):
    local_backend.models[0].capabilities = {}
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="tool_use", complexity="medium", required_capabilities=["tool_call"], sensitivity="public",
            confidence=0.9, recommended_tier="local", rationale_summary="tool use",
        )),
    )
    response = TestClient(create_app(RouterService(router=router))).post(
        "/v1/chat/completions",
        json={
            "model": "local-first-router",
            "messages": [{"role": "tool", "content": "<path>/private/tmp/fixture</path>"}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}],
        },
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["required_capabilities"] == ["tool_call"]
    assert detail["sensitivity"] == "public"
    assert detail["trace_id"].startswith("route-")
    assert "private/tmp" not in response.text


def test_api_passes_explicit_read_only_tool_authority_to_aggressive_policy(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "tool", "choices": [{"message": {"tool_calls": [{"id": "1"}]}}]})

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="tool_use", complexity="medium", required_capabilities=["tool_call"], sensitivity="public",
            confidence=0.9, recommended_tier="cheap_remote", rationale_summary="tool use",
        )),
        policy=RouterPolicy(allow_remote=True, profile="aggressive_local", max_local_tool_authority="read_only"),
    )
    response = TestClient(create_app(RouterService(router=router))).post(
        "/v1/chat/completions",
        json={
            "model": "local-first-router",
            "messages": [{"role": "user", "content": "inspect this"}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}],
            "router": {"tool_authority": "read_only"},
        },
    )
    assert response.status_code == 200
    assert response.headers["x-local-first-route-reason"] == "aggressive_local_read_only_tool"


def test_api_accepts_configured_tool_authority_header_for_harness(local_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "tool", "choices": [{"message": {"tool_calls": [{"id": "1"}]}}]})

    local_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="tool_use", complexity="medium", required_capabilities=["tool_call"], sensitivity="public",
            confidence=0.9, recommended_tier="cheap_remote", rationale_summary="tool use",
        )),
        policy=RouterPolicy(
            profile="aggressive_local",
            max_local_tool_authority="read_only",
            trust_tool_authority_header=True,
        ),
    )
    response = TestClient(create_app(RouterService(router=router))).post(
        "/v1/chat/completions",
        headers={"X-Local-First-Tool-Authority": "read_only"},
        json={
            "model": "local-first-router",
            "messages": [{"role": "user", "content": "inspect this"}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}],
        },
    )
    assert response.status_code == 200
    assert response.headers["x-local-first-route-reason"] == "aggressive_local_read_only_tool"


def test_api_ignores_tool_authority_header_by_default(local_backend, remote_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "remote", "choices": [{"message": {"content": "remote"}}]})

    remote_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="tool_use", complexity="medium", required_capabilities=["tool_call"], sensitivity="public",
            confidence=0.9, recommended_tier="cheap_remote", rationale_summary="tool use",
        )),
        policy=RouterPolicy(allow_remote=True, profile="aggressive_local", max_local_tool_authority="read_only"),
    )
    response = TestClient(create_app(RouterService(router=router))).post(
        "/v1/chat/completions",
        headers={"X-Local-First-Tool-Authority": "read_only"},
        json={
            "model": "local-first-router",
            "messages": [{"role": "user", "content": "inspect this"}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}],
        },
    )
    assert response.status_code == 200
    assert response.headers["x-local-first-route-reason"] == "policy_fallback"


def test_read_only_header_cannot_downgrade_advertised_execute_tool(local_backend, remote_backend):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "remote", "choices": [{"message": {"content": "remote"}}]})

    remote_backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    router = Router(
        backends=[local_backend, remote_backend],
        classifier=FakeClassifier(RoutingDecision(
            intent="tool_use", complexity="medium", required_capabilities=["tool_call"], sensitivity="public",
            confidence=0.9, recommended_tier="cheap_remote", rationale_summary="tool use",
        )),
        policy=RouterPolicy(
            allow_remote=True,
            profile="aggressive_local",
            max_local_tool_authority="read_only",
            trust_tool_authority_header=True,
        ),
    )
    service = RouterService(router=router)
    response = TestClient(create_app(service)).post(
        "/v1/chat/completions",
        headers={"X-Local-First-Tool-Authority": "read_only"},
        json={
            "messages": [{"role": "user", "content": "inspect this"}],
            "tools": [{"type": "function", "function": {"name": "run_command"}}],
        },
    )
    assert response.status_code == 200
    assert service.router.audit.events[0].selected_tier == "premium_remote"
