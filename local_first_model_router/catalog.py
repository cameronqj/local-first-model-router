"""Model discovery, normalization, cache, and descriptive metadata."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

ModelStatus = Literal["loaded", "loading", "unloaded", "sleeping", "unavailable", "failed"]
_STATUS_PRIORITY = {"failed": 0, "unavailable": 1, "unloaded": 2, "loading": 3, "sleeping": 4, "loaded": 5}


class CapabilityInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    declared: Optional[bool] = None
    measured: Optional[bool] = None

    @property
    def known_supported(self) -> bool:
        return self.measured is True or (self.measured is None and self.declared is True)


class PerformanceMetrics(BaseModel):
    time_to_first_token_ms: Optional[float] = Field(default=None, ge=0)
    tokens_per_second: Optional[float] = Field(default=None, ge=0)
    latency_ms: Optional[float] = Field(default=None, ge=0)
    task_success_rate: Optional[float] = Field(default=None, ge=0, le=1)
    estimated_cost_per_request: Optional[float] = Field(default=None, ge=0)


class ModelRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    status: ModelStatus = "unavailable"
    context_length: Optional[int] = Field(default=None, ge=1)
    parameter_count: Optional[int] = Field(default=None, ge=1)
    file_size_bytes: Optional[int] = Field(default=None, ge=1)
    architecture: Optional[str] = None
    capabilities: dict[str, CapabilityInfo] = Field(default_factory=dict)
    performance: PerformanceMetrics = Field(default_factory=PerformanceMetrics)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def supports(self, capability: str) -> bool:
        info = self.capabilities.get(capability)
        return info is not None and info.known_supported


def _prefer_record(current: ModelRecord, candidate: ModelRecord) -> ModelRecord:
    """Merge duplicate inventory entries without allowing a weaker status to win."""

    if _STATUS_PRIORITY[candidate.status] > _STATUS_PRIORITY[current.status]:
        return candidate
    return current


def _first(item: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if item.get(name) is not None:
            return item[name]
    for nested_name in ("meta", "details"):
        nested = item.get(nested_name)
        if isinstance(nested, Mapping):
            for name in names:
                if nested.get(name) is not None:
                    return nested[name]
    return None


def _status(value: Any, *, default: ModelStatus = "unavailable") -> ModelStatus:
    if isinstance(value, Mapping):
        value = value.get("value") or value.get("status")
    normalized = str(value or "").lower().replace("-", "_")
    aliases = {"ready": "loaded", "active": "loaded", "sleep": "sleeping", "error": "failed"}
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in {"loaded", "loading", "unloaded", "sleeping", "unavailable", "failed"} else default


def _capabilities(item: Mapping[str, Any]) -> dict[str, CapabilityInfo]:
    raw = item.get("capabilities") or item.get("capability") or {}
    result: dict[str, CapabilityInfo] = {}
    if isinstance(raw, Mapping):
        for name, value in raw.items():
            if isinstance(value, Mapping):
                result[str(name)] = CapabilityInfo(
                    declared=value.get("declared"), measured=value.get("measured")
                )
            elif isinstance(value, bool):
                result[str(name)] = CapabilityInfo(declared=value)
    for name in ("structured_output", "tool_call", "long_context", "vision", "embedding"):
        if name in item and name not in result:
            result[name] = CapabilityInfo(declared=item[name] if isinstance(item[name], bool) else None)
    return result


def normalize_model_entry(item: Mapping[str, Any], *, source: str) -> ModelRecord:
    """Normalize both llama.cpp inventories and standard OpenAI model entries."""

    model_id = _first(item, "id", "model", "name", "model_id")
    if not model_id:
        raise ValueError("model entry is missing an id")
    metadata = dict(item)
    architecture = _first(item, "architecture", "arch")
    if isinstance(architecture, Mapping):
        architecture = architecture.get("name") or architecture.get("type") or ",".join(
            str(value) for value in architecture.get("input_modalities", [])
        )
    return ModelRecord(
        id=str(model_id),
        source=source,
        status=_status(_first(item, "status", "state"), default="loaded" if source == "openai" else "unavailable"),
        context_length=_first(item, "context_length", "context_window", "n_ctx", "max_context_length"),
        parameter_count=_first(item, "parameter_count", "parameters", "n_params"),
        file_size_bytes=_first(item, "file_size_bytes", "file_size", "size"),
        architecture=str(architecture) if architecture is not None else None,
        capabilities=_capabilities(item),
        metadata=metadata,
    )


def normalize_models_payload(payload: Any, *, source: str) -> list[ModelRecord]:
    """Normalize standard `/v1/models` or llama.cpp router `/models` payloads."""

    if isinstance(payload, Mapping):
        items = payload.get("data") or payload.get("models") or payload.get("model") or []
    else:
        items = payload
    if not isinstance(items, list):
        raise ValueError("model inventory must contain a list")
    records = []
    for item in items:
        if isinstance(item, str):
            item = {"id": item}
        if isinstance(item, Mapping):
            records.append(normalize_model_entry(item, source=source))
    return records


def router_inventory_url(base_url: str) -> str:
    parsed = urlsplit(base_url.rstrip("/"))
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parsed.scheme, parsed.netloc, f"{path}/models", "", ""))


class ModelCatalog:
    """A small TTL cache; capability probes and performance stay separate fields."""

    def __init__(self, *, refresh_seconds: float = 30.0, clock: callable = time.monotonic) -> None:
        self.refresh_seconds = refresh_seconds
        self.clock = clock
        self._records: dict[str, ModelRecord] = {}
        self._refreshed_at: Optional[float] = None

    @property
    def refreshed_at(self) -> Optional[float]:
        return self._refreshed_at

    def replace(self, records: Iterable[ModelRecord]) -> None:
        merged: dict[str, ModelRecord] = {}
        for record in records:
            merged[record.id] = _prefer_record(merged[record.id], record) if record.id in merged else record
        self._records = merged
        self._refreshed_at = self.clock()

    def list(self) -> list[ModelRecord]:
        return list(self._records.values())

    def get(self, model_id: str) -> Optional[ModelRecord]:
        return self._records.get(model_id)

    def is_fresh(self) -> bool:
        return self._refreshed_at is not None and self.clock() - self._refreshed_at < self.refresh_seconds

    def refresh_from_payloads(self, payloads: Iterable[tuple[Any, str]]) -> list[ModelRecord]:
        records = [record for payload, source in payloads for record in normalize_models_payload(payload, source=source)]
        self.replace(records)
        return records


def discover_llama_models(
    base_url: str, *, client: Optional[httpx.Client] = None, timeout_seconds: float = 2.0
) -> list[ModelRecord]:
    """Try standard `/v1/models`, then llama.cpp router-mode `/models`."""

    own_client = client is None
    http = client or httpx.Client(timeout=timeout_seconds)
    try:
        responses: list[tuple[Any, str]] = []
        standard_url = f"{base_url.rstrip('/')}/models"
        response = http.get(standard_url, timeout=timeout_seconds)
        if response.is_success:
            responses.append((response.json(), "openai"))
        router_url = router_inventory_url(base_url)
        if router_url != standard_url:
            response = http.get(router_url, timeout=timeout_seconds)
            if response.is_success:
                responses.append((response.json(), "llama_router"))
        merged: dict[str, ModelRecord] = {}
        for payload, source in responses:
            for record in normalize_models_payload(payload, source=source):
                merged[record.id] = _prefer_record(merged[record.id], record) if record.id in merged else record
        return list(merged.values())
    finally:
        if own_client:
            http.close()
