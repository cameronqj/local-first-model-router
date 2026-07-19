from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _module():
    path = Path(__file__).parents[1] / "eval" / "check_redaction.py"
    spec = spec_from_file_location("check_redaction", path)
    assert spec and spec.loader
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tracked_evaluation_artifacts_are_redacted():
    violations = _module().check_tracked_artifacts(Path(__file__).parents[1])
    assert violations == []


def test_redaction_checker_rejects_raw_content_keys():
    assert _module()._walk({"nested": {"messages": ["sensitive"]}}) == ["$.nested.messages"]
