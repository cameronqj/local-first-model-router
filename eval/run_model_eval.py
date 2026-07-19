#!/usr/bin/env python3
"""Run lightweight capability probes against an OpenAI-compatible model server."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from local_first_model_router.catalog import ModelRecord, discover_llama_models


def _usage(body: Any) -> dict[str, int]:
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return {}
    result: dict[str, int] = {}
    for key in ("input_tokens", "output_tokens", "total_tokens", "prompt_tokens", "completion_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            result[key] = value
    for details_key, output_key in (("input_tokens_details", "cached_tokens"), ("prompt_tokens_details", "cached_tokens")):
        details = usage.get(details_key)
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            result[output_key] = details["cached_tokens"]
    return result


def _result(
    name: str,
    *,
    supported: Optional[bool],
    started: float,
    status_code: Optional[int] = None,
    body: Any = None,
    failure: Optional[str] = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "probe": name,
        "supported": supported,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "http_status": status_code,
        "usage": _usage(body),
    }
    if failure:
        result["failure"] = failure
    return result


def _message_content(body: Any) -> str:
    try:
        content = body["choices"][0]["message"].get("content", "")
    except (KeyError, IndexError, TypeError):
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _chat_probe(
    client: httpx.Client,
    base_url: str,
    model: str,
    name: str,
    payload: dict[str, Any],
    validator: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = client.post(f"{base_url.rstrip('/')}/chat/completions", json={"model": model, **payload})
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code >= 400:
            return _result(name, supported=False, started=started, status_code=response.status_code, body=body, failure="http_error")
        if not isinstance(body, dict):
            return _result(name, supported=False, started=started, status_code=response.status_code, failure="non_object_response")
        supported = validator(body) if validator else True
        return _result(
            name,
            supported=supported,
            started=started,
            status_code=response.status_code,
            body=body,
            failure=None if supported else "probe_contract_failed",
        )
    except httpx.HTTPError as exc:
        return _result(name, supported=False, started=started, failure=type(exc).__name__)


def _responses_probe(client: httpx.Client, base_url: str, model: str, timeout_name: str) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = client.post(
            f"{base_url.rstrip('/')}/responses",
            json={"model": model, "input": "Reply with exactly MODEL_EVAL_RESPONSES_OK", "max_output_tokens": 16},
        )
        try:
            body = response.json()
        except ValueError:
            body = None
        supported = response.status_code < 400 and isinstance(body, dict) and body.get("object") == "response"
        return _result(
            timeout_name,
            supported=supported,
            started=started,
            status_code=response.status_code,
            body=body,
            failure=None if supported else "responses_contract_failed",
        )
    except httpx.HTTPError as exc:
        return _result(timeout_name, supported=False, started=started, failure=type(exc).__name__)


def _image_data_url(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def evaluate_model(
    client: httpx.Client,
    base_url: str,
    record: ModelRecord,
    *,
    image_data_url: Optional[str],
    probe_long_context: bool,
    probe_responses: bool,
    long_context_chars: int,
) -> dict[str, Any]:
    model = record.id
    probes: list[dict[str, Any]] = []
    probes.append(_chat_probe(
        client, base_url, model, "text",
        {"messages": [{"role": "user", "content": "Reply with exactly MODEL_EVAL_TEXT_OK"}], "max_tokens": 16, "temperature": 0},
        validator=lambda body: _message_content(body).strip() == "MODEL_EVAL_TEXT_OK",
    ))

    def has_tool_call(body: dict[str, Any]) -> bool:
        try:
            calls = body["choices"][0]["message"].get("tool_calls")
        except (KeyError, IndexError, TypeError):
            return False
        return isinstance(calls, list) and bool(calls)

    probes.append(_chat_probe(
        client, base_url, model, "tool_call",
        {
            "messages": [{"role": "user", "content": "Call model_eval_echo with value smoke."}],
            "tools": [{"type": "function", "function": {"name": "model_eval_echo", "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}}}],
            "tool_choice": {"type": "function", "function": {"name": "model_eval_echo"}},
            "max_tokens": 64,
            "temperature": 0,
        },
        validator=has_tool_call,
    ))

    def valid_json_object(body: dict[str, Any]) -> bool:
        try:
            parsed = json.loads(_message_content(body))
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(parsed, dict) and parsed.get("ok") is True

    probes.append(_chat_probe(
        client, base_url, model, "structured_output",
        {"messages": [{"role": "user", "content": "Return JSON exactly like {\"ok\":true}."}], "response_format": {"type": "json_object"}, "max_tokens": 32, "temperature": 0},
        validator=valid_json_object,
    ))

    if image_data_url is None:
        probes.append({"probe": "vision", "supported": None, "latency_ms": None, "http_status": None, "usage": {}, "status": "skipped", "failure": "no_image_fixture"})
    else:
        probes.append(_chat_probe(client, base_url, model, "vision", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe this image in one short sentence."}, {"type": "image_url", "image_url": {"url": image_data_url}}]}], "max_tokens": 64, "temperature": 0}))

    if probe_long_context:
        context = "context marker\n" * max(1, long_context_chars // 15)
        probes.append(_chat_probe(client, base_url, model, "long_context", {"messages": [{"role": "user", "content": f"{context}\nReply with exactly MODEL_EVAL_LONG_CONTEXT_OK"}], "max_tokens": 16, "temperature": 0}))
    else:
        probes.append({"probe": "long_context", "supported": None, "latency_ms": None, "http_status": None, "usage": {}, "status": "skipped", "failure": "probe_disabled"})

    if probe_responses:
        probes.append(_responses_probe(client, base_url, model, "responses"))
    else:
        probes.append({"probe": "responses", "supported": None, "latency_ms": None, "http_status": None, "usage": {}, "status": "skipped", "failure": "probe_disabled"})

    measured = {probe["probe"]: probe["supported"] for probe in probes if probe.get("supported") is not None}
    config_capability_names = {"tool_call", "structured_output", "vision", "long_context", "responses"}
    capabilities = {
        name: True
        for name, supported in measured.items()
        if supported and name in config_capability_names
    }
    return {
        "model": model,
        "discovered_status": record.status,
        "declared_capabilities": {name: info.model_dump() for name, info in record.capabilities.items()},
        "measured_capabilities": measured,
        "config_fragment": {"local": {"base_url": base_url, "model": model, "capabilities": capabilities}},
        "probes": probes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
    parser.add_argument("--model", action="append", help="model ID; repeat to select several")
    parser.add_argument("--include-unloaded", action="store_true")
    parser.add_argument("--image", type=Path, help="optional local image fixture for the vision probe")
    parser.add_argument("--probe-long-context", action="store_true")
    parser.add_argument("--probe-responses", action="store_true")
    parser.add_argument("--long-context-chars", type=int, default=12000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--api-key-env", help="environment variable containing a bearer token")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config-output", type=Path, help="write a config fragment; requires exactly one --model")
    args = parser.parse_args()

    headers = {}
    if args.api_key_env:
        import os
        key = os.getenv(args.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
    with httpx.Client(timeout=args.timeout, headers=headers) as client:
        records = discover_llama_models(args.base_url, client=client, timeout_seconds=args.timeout)
        eligible = records if args.include_unloaded else [record for record in records if record.status in {"loaded", "sleeping"}]
        selected_ids = args.model or [record.id for record in eligible]
        by_id = {record.id: record for record in records}
        missing = [model for model in selected_ids if model not in by_id]
        if missing:
            raise SystemExit(f"model(s) not found in inventory: {', '.join(missing)}")
        image_data_url = _image_data_url(args.image)
        report = {
            "schema_version": 1,
            "experiment": "lightweight-model-capability-evaluation",
            "base_url": args.base_url,
            "model_selection": "explicit" if args.model else "loaded_or_sleeping_inventory",
            "raw_prompts_saved": False,
            "raw_responses_saved": False,
            "discovered_models": [{"id": record.id, "status": record.status, "context_length": record.context_length, "parameter_count": record.parameter_count, "architecture": record.architecture} for record in records],
            "models": [evaluate_model(client, args.base_url, by_id[model], image_data_url=image_data_url, probe_long_context=args.probe_long_context, probe_responses=args.probe_responses, long_context_chars=args.long_context_chars) for model in selected_ids if args.include_unloaded or by_id[model].status in {"loaded", "sleeping"}],
        }
    if args.config_output:
        if len(report["models"]) != 1:
            raise SystemExit("--config-output requires exactly one eligible --model")
        args.config_output.parent.mkdir(parents=True, exist_ok=True)
        args.config_output.write_text(json.dumps(report["models"][0]["config_fragment"], indent=2) + "\n", encoding="utf-8")
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
