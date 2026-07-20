from local_first_model_router.metrics import usage_from_response
from local_first_model_router.probes import capability_probe_result, measure_call


def test_performance_probe_records_transport_only():
    ticks = iter([1.0, 1.25])
    result, sample = measure_call(lambda: {"ok": True}, clock=lambda: next(ticks), output_tokens=50)
    assert result == {"ok": True}
    assert sample.latency_ms == 250.0
    assert sample.tokens_per_second == 200.0
    assert "quality" not in str(sample)


def test_capability_probe_has_explicit_evidence():
    assert capability_probe_result(capability="vision", supported=False, evidence="probe_not_run") == {
        "capability": "vision", "supported": False, "evidence": "probe_not_run"
    }


def test_usage_normalization_accepts_chat_and_responses_shapes():
    chat = usage_from_response({"usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}})
    responses = usage_from_response({"usage": {"input_tokens": 7, "output_tokens": 11, "total_tokens": 18}})
    assert chat is not None and chat.input_tokens == 2 and chat.output_tokens == 3
    assert responses is not None and responses.input_tokens == 7 and responses.output_tokens == 11
    assert usage_from_response({"id": "without-usage"}) is None


def test_usage_normalization_accepts_provider_normalized_usage_shape():
    usage = usage_from_response({
        "x-opencode-type": "inference-cost",
        "normalizedUsage": {
            "inputTokens": 10,
            "outputTokens": 4,
            "reasoningTokens": 2,
            "cacheReadTokens": 3,
            "cacheWrite5mTokens": 1,
            "cacheWrite1hTokens": 2,
        },
    })
    assert usage is not None
    assert usage.input_tokens == 10
    assert usage.output_tokens == 4
    assert usage.reasoning_tokens == 2
    assert usage.cache_read_tokens == 3
    assert usage.cache_write_tokens == 3
    assert usage.total_tokens is None
