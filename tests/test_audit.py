import json

from local_first_model_router.audit import (
    AuditRecorder,
    RouteAudit,
    RouteUsage,
    contains_sensitive_value,
)


def test_default_audit_record_contains_safe_fields_only():
    recorder = AuditRecorder()
    recorder.record(RouteAudit(
        trace_id="route-test", intent="routine", complexity="low", confidence=0.9,
        selected_tier="local", selected_model="local-model", reason_code="routine_local", fallback_used=False,
    ))
    rendered = str(recorder.diagnostics())
    assert "route-test" in rendered
    assert not contains_sensitive_value(recorder.diagnostics(), ["raw prompt", "api-key"])


def test_sanitized_jsonl_audit_log_is_written(tmp_path):
    path = tmp_path / "router-audit.jsonl"
    recorder = AuditRecorder(log_path=str(path))
    recorder.record(RouteAudit(
        trace_id="route-file", intent="routine", complexity="low", confidence=0.9,
        selected_tier="local", selected_model="local-model", reason_code="routine_local", fallback_used=False,
    ))
    line = json.loads(path.read_text().strip())
    assert line["trace_id"] == "route-file"
    assert "raw prompt" not in path.read_text()


def test_usage_event_can_record_unreported_cost_and_latency_status():
    event = RouteUsage(
        trace_id="route-usage",
        selected_tier="local",
        selected_model="local-model",
        latency_ms=12.5,
        accounting_status="unreported",
    )
    assert event.usage is None
    assert event.cost_status == "not_inferred"
    assert event.latency_ms == 12.5
