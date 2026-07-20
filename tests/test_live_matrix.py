from eval.run_aggressive_live_matrix import _accounting_check, _quality_comparison


def _arm(name, tasks, *, missing=0.0):
    usage = {
        tier: {
            "route_count": 10,
            "reported_count": round(10 * (1 - missing)),
            "unreported_count": round(10 * missing),
            "unreported_rate": missing,
        }
        for tier in ("local", "cheap_remote", "premium_remote")
    }
    return {
        "arm": name,
        "repeat": 1,
        "tasks": tasks,
        "summary": {"audit": {"usage_by_tier": usage}},
    }


def _task(task_id, passed, tier, model):
    return {
        "task_id": task_id,
        "passed": passed,
        "route_records": [{"selected_tier": tier, "selected_model": model}],
    }


def test_quality_comparison_excludes_same_routed_tasks():
    conservative = _arm("conservative", [
        _task("privacy", False, "local", "local"),
        _task("coding", True, "local", "local"),
    ])
    aggressive = _arm("aggressive_local", [
        _task("privacy", True, "local", "local"),
        _task("coding", True, "local", "local"),
    ])
    premium = _arm("forced_premium", [
        _task("privacy", True, "local", "local"),
        _task("coding", False, "premium_remote", "premium"),
    ])

    result = _quality_comparison(conservative, aggressive, premium)

    assert result["same_routed_task_count"] == 1
    assert result["discriminative_task_count"] == 1
    assert result["status"] == "inconclusive"


def test_accounting_check_rejects_missing_or_skewed_usage():
    conservative = _arm("conservative", [], missing=0.0)
    aggressive = _arm("aggressive_local", [], missing=0.0)
    premium = _arm("forced_premium", [], missing=0.1)

    result = _accounting_check(conservative, aggressive, premium)

    assert result["status"] == "not_evaluable"
    assert result["high_missing_rates"]
    assert result["cross_arm_missing_rate_skew"]


def test_accounting_check_accepts_complete_balanced_usage():
    arms = [_arm(name, [], missing=0.0) for name in ("conservative", "aggressive_local", "forced_premium")]
    assert _accounting_check(*arms)["status"] == "evaluable"
