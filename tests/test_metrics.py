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
