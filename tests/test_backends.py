import httpx
import pytest

from local_first_model_router.backends import LlamaCppBackend
from local_first_model_router.catalog import ModelRecord
from local_first_model_router.errors import ProviderError


def test_pinned_local_stream_retries_transient_cold_start_failure():
    responses = iter(
        [
            httpx.Response(503, request=httpx.Request("POST", "http://local/v1/chat/completions")),
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"data: {\"choices\": []}\n\ndata: [DONE]\n\n",
                request=httpx.Request("POST", "http://local/v1/chat/completions"),
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return next(responses)

    model = ModelRecord(id="local-model", source="llama_router", status="unloaded")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = LlamaCppBackend(
        base_url="http://local/v1",
        models=[model],
        client=client,
        on_demand_model_id=model.id,
        cold_start_retry_delay_seconds=0,
    )

    assert b"".join(backend.stream({"model": model.id, "messages": [], "stream": True}))


def test_non_pinned_local_stream_does_not_retry_provider_failure():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = LlamaCppBackend(
        base_url="http://local/v1",
        models=[ModelRecord(id="local-model", source="llama_router", status="loaded")],
        client=client,
    )

    with pytest.raises(ProviderError):
        list(backend.stream({"model": "local-model", "messages": [], "stream": True}))
    assert calls == 1


def test_provider_error_captures_bounded_sanitized_response_detail():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "param": "messages.3.tool_call_id",
                    "message": "tool_call_id is not valid for this continuation " + ("x" * 700),
                }
            },
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = LlamaCppBackend(
        base_url="http://local/v1",
        models=[ModelRecord(id="local-model", source="llama.cpp", status="loaded")],
        client=client,
    )

    with pytest.raises(ProviderError) as raised:
        backend.complete({"model": "local-model", "messages": [], "stream": False})

    detail = raised.value.response_detail
    assert detail is not None
    assert "tool_call_id" in detail
    assert len(detail) <= 500


def test_stream_provider_error_captures_response_detail_after_reading_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"message": "invalid tool continuation", "param": "messages.3"}},
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = LlamaCppBackend(
        base_url="http://local/v1",
        models=[ModelRecord(id="local-model", source="llama.cpp", status="loaded")],
        client=client,
    )

    with pytest.raises(ProviderError) as raised:
        list(backend.stream({"model": "local-model", "messages": [], "stream": True}))

    assert raised.value.response_detail == "param=messages.3; message=invalid tool continuation"
