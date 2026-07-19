from local_first_model_router.audit import AuditRecorder, RouteAudit, contains_sensitive_value


def test_default_audit_record_contains_safe_fields_only():
    recorder = AuditRecorder()
    recorder.record(RouteAudit(
        trace_id="route-test", intent="routine", complexity="low", confidence=0.9,
        selected_tier="local", selected_model="local-model", reason_code="routine_local", fallback_used=False,
    ))
    rendered = str(recorder.diagnostics())
    assert "route-test" in rendered
    assert not contains_sensitive_value(recorder.diagnostics(), ["raw prompt", "api-key"])
