"""Provider-neutral runtime configuration for persistent serving."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from .api import RouterService
from .audit import AuditRecorder, configure_logging
from .backends import BackendTier, LlamaCppBackend, OpenAICompatibleBackend
from .catalog import CapabilityInfo, ModelCatalog, ModelRecord, discover_llama_models
from .classifier import LocalClassifier
from .embedding import EmbeddingClassifier
from .policy import RouterPolicy
from .routing import Router


class EndpointConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    model: Optional[str] = None
    api_key_env: Optional[str] = None
    enabled: bool = True
    timeout_seconds: float = Field(default=30.0, gt=0)
    capabilities: dict[str, bool] = Field(default_factory=dict)
    supports_stream_usage: bool = True


class ClassifierConfig(EndpointConfig):
    kind: Literal["embedding", "generative"] = "embedding"
    timeout_seconds: float = Field(default=2.0, gt=0)
    max_tokens: int = Field(default=160, gt=0, le=512)
    routine_min_similarity: float = Field(default=0.45, ge=-1, le=1)
    routine_min_margin: float = Field(default=0.01, ge=0, le=2)
    complex_min_similarity: float = Field(default=0.45, ge=-1, le=1)
    complex_min_margin: float = Field(default=0.01, ge=0, le=2)
    artifact_path: Optional[str] = None


class SecurityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingress_token_env: Optional[str] = None


class ProviderConfig(EndpointConfig):
    name: str
    tier: BackendTier


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    audit_log_path: Optional[str] = "router-audit.jsonl"
    debug: bool = False


class RouterFileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    local: EndpointConfig = Field(
        default_factory=lambda: EndpointConfig(
            base_url="http://localhost:8080/v1", model="local-model"
        )
    )
    classifier: Optional[ClassifierConfig] = None
    routing_model_alias: str = "local-first-router"
    backends: list[ProviderConfig] = Field(default_factory=list)
    policy: dict[str, Any] = Field(default_factory=dict)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    catalog_refresh_seconds: float = Field(default=30.0, gt=0)


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    return value if value not in {None, ""} else default


def _environment_config() -> dict[str, Any]:
    local_base = _env("LOCAL_BASE_URL", "http://localhost:8080/v1")
    local_model = _env("LOCAL_MODEL", "local-model")
    classifier_base = _env("CLASSIFIER_BASE_URL", "http://127.0.0.1:8803/v1")
    classifier_model = _env("CLASSIFIER_MODEL", "embeddinggemma-300m-qat-Q8_0.gguf")
    classifier_kind = _env("CLASSIFIER_KIND", "embedding")
    classifier: dict[str, Any] = {
        "kind": classifier_kind,
        "base_url": classifier_base,
        "model": classifier_model,
        "timeout_seconds": float(_env("CLASSIFIER_TIMEOUT_SECONDS", "2.0")),
        "max_tokens": int(_env("CLASSIFIER_MAX_TOKENS", "160")),
        "routine_min_similarity": float(_env("CLASSIFIER_ROUTINE_MIN_SIMILARITY", "0.45")),
        "routine_min_margin": float(_env("CLASSIFIER_ROUTINE_MIN_MARGIN", "0.01")),
        "complex_min_similarity": float(_env("CLASSIFIER_COMPLEX_MIN_SIMILARITY", "0.45")),
        "complex_min_margin": float(_env("CLASSIFIER_COMPLEX_MIN_MARGIN", "0.01")),
        "artifact_path": _env("CLASSIFIER_ARTIFACT_PATH"),
    }
    backends: list[dict[str, Any]] = []
    for index in range(1, 10):
        base_url = _env(
            f"THIRD_PARTY_INFERENCE_BASE_URL_{index}",
            _env(f"THIRD_PARTY_BASE_URL_{index}"),
        )
        if not base_url:
            continue
        capabilities = {
            capability: True
            for capability in ("responses", "structured_output", "tool_call", "long_context", "vision", "embedding")
            if _env(f"THIRD_PARTY_SUPPORTS_{capability.upper()}_{index}", "0") == "1"
        }
        backends.append(
            {
                "name": _env(f"THIRD_PARTY_NAME_{index}", f"third-party-{index}"),
                "tier": _env(f"THIRD_PARTY_TIER_{index}", "cheap_remote"),
                "base_url": base_url,
                "model": _env(f"THIRD_PARTY_MODEL_{index}"),
                "api_key_env": _env(
                    f"THIRD_PARTY_API_KEY_ENV_{index}", f"THIRD_PARTY_INFERENCE_KEY_{index}"
                ),
                "timeout_seconds": float(_env(f"THIRD_PARTY_TIMEOUT_SECONDS_{index}", "30")),
                "capabilities": capabilities,
                "enabled": _env(f"THIRD_PARTY_ENABLED_{index}", "1") == "1",
            }
        )
    return {
        "local": {"base_url": local_base, "model": local_model},
        "classifier": classifier,
        "backends": backends,
        "policy": {"allow_remote": _env("ALLOW_REMOTE", "0") == "1"},
        "logging": {
            "level": _env("ROUTER_LOG_LEVEL", "INFO"),
            "audit_log_path": _env("ROUTER_AUDIT_LOG_PATH", "router-audit.jsonl"),
            "debug": _env("ROUTER_DEBUG", "0") == "1",
        },
        "security": {"ingress_token_env": _env("ROUTER_INGRESS_TOKEN_ENV")},
    }


def load_config(path: Optional[str] = None) -> RouterFileConfig:
    """Load a secret-free JSON config and credentials from environment variables."""

    load_dotenv()
    if path:
        with Path(path).open(encoding="utf-8") as handle:
            return RouterFileConfig.model_validate(json.load(handle))
    return RouterFileConfig.model_validate(_environment_config())


def _api_key(config: EndpointConfig) -> Optional[str]:
    return os.getenv(config.api_key_env) if config.api_key_env else None


def _client(config: EndpointConfig, api_key: Optional[str]) -> httpx.Client:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.Client(headers=headers, timeout=config.timeout_seconds)


def _fallback_model(config: EndpointConfig, *, source: str) -> list[ModelRecord]:
    return [ModelRecord(id=config.model, source=source, status="loaded")] if config.model else []


def _apply_declared_capabilities(records: list[ModelRecord], config: EndpointConfig) -> list[ModelRecord]:
    """Overlay operator declarations without turning metadata into measurements."""

    if not config.capabilities:
        return records
    return [
        record.model_copy(
            update={
                "capabilities": {
                    **record.capabilities,
                    **{
                        name: CapabilityInfo(declared=supported)
                        for name, supported in config.capabilities.items()
                    },
                }
            }
        )
        for record in records
    ]


def _discover(config: EndpointConfig, *, source: str, api_key: Optional[str]) -> tuple[httpx.Client, list[ModelRecord]]:
    client = _client(config, api_key)
    try:
        records = discover_llama_models(config.base_url, client=client, timeout_seconds=config.timeout_seconds)
    except (httpx.HTTPError, ValueError):
        records = []
    if config.model:
        selected = [record for record in records if record.id == config.model]
        records = selected or _fallback_model(config, source=source)
    return client, _apply_declared_capabilities(records, config)


def build_service(
    config_path: Optional[str] = None,
    *,
    log_level: Optional[str] = None,
    audit_log_path: Optional[str] = None,
    debug: Optional[bool] = None,
) -> RouterService:
    """Construct a persistent service from generic local/provider configuration."""

    config = load_config(config_path)
    effective_log_path = audit_log_path if audit_log_path is not None else config.logging.audit_log_path
    effective_debug = debug if debug is not None else config.logging.debug
    effective_level = log_level or ("DEBUG" if effective_debug else config.logging.level)
    configure_logging(effective_level)
    classifier_config = config.classifier or ClassifierConfig(
        base_url="http://127.0.0.1:8803/v1", model="embeddinggemma-300m-qat-Q8_0.gguf"
    )
    local_key = _api_key(config.local)
    local_client, local_records = _discover(config.local, source="local", api_key=local_key)
    local = LlamaCppBackend(
        base_url=config.local.base_url,
        models=local_records,
        client=local_client,
        api_key=local_key,
        on_demand_model_id=config.local.model,
        supports_stream_usage=config.local.supports_stream_usage,
    )
    if classifier_config.kind == "embedding":
        classifier = EmbeddingClassifier(
            base_url=classifier_config.base_url,
            model=classifier_config.model or "embedding-classifier",
            timeout_seconds=classifier_config.timeout_seconds,
            routine_min_similarity=classifier_config.routine_min_similarity,
            routine_min_margin=classifier_config.routine_min_margin,
            complex_min_similarity=classifier_config.complex_min_similarity,
            complex_min_margin=classifier_config.complex_min_margin,
            artifact_path=classifier_config.artifact_path,
            api_key=_api_key(classifier_config),
        )
    else:
        classifier = LocalClassifier(
            base_url=classifier_config.base_url,
            model=classifier_config.model or config.local.model or "local-classifier",
            timeout_seconds=classifier_config.timeout_seconds,
            max_tokens=classifier_config.max_tokens,
            api_key=_api_key(classifier_config),
        )

    backends = [local]
    catalog_records = list(local_records)
    for provider in config.backends:
        if not provider.enabled:
            continue
        key = _api_key(provider)
        client, records = _discover(provider, source=provider.name, api_key=key)
        backend = OpenAICompatibleBackend(
            name=provider.name,
            tier=provider.tier,
            base_url=provider.base_url,
            models=records,
            enabled=True,
            client=client,
            api_key=key,
            supports_stream_usage=provider.supports_stream_usage,
        )
        backends.append(backend)
        catalog_records.extend(records)

    policy = RouterPolicy(**config.policy)
    router = Router(
        backends=backends,
        classifier=classifier,
        policy=policy,
        audit=AuditRecorder(debug=effective_debug, log_path=effective_log_path),
    )
    catalog = ModelCatalog(refresh_seconds=config.catalog_refresh_seconds)
    catalog.replace(catalog_records)
    ingress_token = os.getenv(config.security.ingress_token_env) if config.security.ingress_token_env else None
    return RouterService(
        router=router,
        catalog=catalog,
        routing_model_alias=config.routing_model_alias,
        ingress_token=ingress_token,
    )
