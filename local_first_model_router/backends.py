"""OpenAI-compatible backend adapters; SDKs remain optional."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import httpx

from .catalog import ModelRecord
from .errors import ProviderError

BackendTier = Literal["local", "cheap_remote", "premium_remote"]
_LOGGER = logging.getLogger("local_first_model_router.backends")
_ERROR_DETAIL_LIMIT = 500


def _provider_error_detail(response: httpx.Response) -> Optional[str]:
    """Extract a bounded provider complaint without retaining the response body."""

    detail: Any = None
    if not response.is_stream_consumed:
        try:
            response.read()
        except httpx.HTTPError:
            return None
    try:
        body = response.json()
    except (ValueError, TypeError):
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            fields = []
            for key in ("type", "code", "param", "message"):
                value = error.get(key)
                if isinstance(value, (str, int, float)):
                    fields.append(f"{key}={value}")
            detail = "; ".join(fields) or None
        elif isinstance(error, (str, int, float)):
            detail = str(error)
        elif isinstance(body.get("message"), str):
            detail = body["message"]
    if detail is None:
        detail = response.text[:_ERROR_DETAIL_LIMIT]
    detail = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", str(detail))
    detail = re.sub(r"(?i)(api[_-]?key|token|secret)\s*[:=]\s*[^;\s]+", r"\1=[redacted]", detail)
    detail = " ".join(detail.split())[:_ERROR_DETAIL_LIMIT]
    return detail or None


@dataclass
class Backend:
    name: str
    tier: BackendTier
    base_url: str
    models: list[ModelRecord] = field(default_factory=list)
    healthy: bool = True
    enabled: bool = True
    client: Optional[httpx.Client] = None
    api_key: Optional[str] = None
    on_demand_model_id: Optional[str] = None
    supports_stream_usage: bool = True
    cold_start_retry_attempts: int = 2
    cold_start_retry_delay_seconds: float = 0.25

    def _headers(self) -> dict[str, str]:
        if self.api_key and (self.client is None or "authorization" not in self.client.headers):
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def available_models(self) -> list[ModelRecord]:
        return [record for record in self.models if record.status in {"loaded", "sleeping"}]

    def _on_demand_model(self) -> Optional[ModelRecord]:
        """Return the explicitly pinned local model even before it is warm."""

        if not self.on_demand_model_id:
            return None
        return next(
            (
                record
                for record in self.models
                if record.id == self.on_demand_model_id
                and record.status in {"unloaded", "loading"}
            ),
            None,
        )

    def _should_retry_cold_start(self, payload: dict[str, Any], *, status_code: Optional[int], attempt: int) -> bool:
        return (
            self.on_demand_model_id is not None
            and payload.get("model") == self.on_demand_model_id
            and attempt < self.cold_start_retry_attempts
            and (status_code is None or status_code in {500, 502, 503, 504})
        )

    def _wait_before_cold_start_retry(self, attempt: int) -> None:
        delay = self.cold_start_retry_delay_seconds * (2**attempt)
        if delay > 0:
            time.sleep(delay)

    def has_model(self, model_id: str) -> bool:
        return any(record.id == model_id for record in self.models)

    def model(self, model_id: Optional[str] = None) -> Optional[ModelRecord]:
        candidates = self.available_models()
        if model_id:
            match = next((record for record in candidates if record.id == model_id), None)
            if match is not None:
                return match
            return self._on_demand_model() if model_id == self.on_demand_model_id else None
        if self.on_demand_model_id:
            pinned = next((record for record in candidates if record.id == self.on_demand_model_id), None)
            return pinned or self._on_demand_model()
        return candidates[0] if candidates else self._on_demand_model()

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Pass the OpenAI request through without tool-call repair or SDK coupling."""

        return self._complete_at("chat/completions", payload)

    def responses(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Pass an OpenAI Responses request through without provider coupling."""

        return self._complete_at("responses", payload)

    def _complete_at(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}/{endpoint}"
        own_client = self.client is None
        client = self.client or httpx.Client(timeout=60.0)
        attempt = 0
        try:
            while True:
                try:
                    response = client.post(url, json=payload, headers=self._headers())
                except httpx.HTTPError:
                    if not self._should_retry_cold_start(payload, status_code=None, attempt=attempt):
                        raise
                    _LOGGER.debug("retrying pinned local request after transport failure attempt=%d", attempt + 1)
                    self._wait_before_cold_start_retry(attempt)
                    attempt += 1
                    continue
                if response.status_code >= 400 and self._should_retry_cold_start(
                    payload, status_code=response.status_code, attempt=attempt
                ):
                    _LOGGER.debug(
                        "retrying pinned local request after HTTP %d attempt=%d",
                        response.status_code,
                        attempt + 1,
                    )
                    response.close()
                    self._wait_before_cold_start_retry(attempt)
                    attempt += 1
                    continue
                break
            if response.status_code >= 400:
                detail = _provider_error_detail(response)
                raise ProviderError(
                    f"backend returned HTTP {response.status_code}",
                    backend=self.name,
                    status_code=response.status_code,
                    operation=endpoint,
                    response_detail=detail,
                )
            body = response.json()
            if not isinstance(body, dict):
                raise ProviderError(
                    "backend returned a non-object response",
                    backend=self.name,
                    status_code=response.status_code,
                    operation=endpoint,
                )
            if endpoint == "chat/completions" and payload.get("stream") is not True:
                choices = body.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ProviderError(
                        "backend returned no choices",
                        backend=self.name,
                        status_code=response.status_code,
                        operation=endpoint,
                    )
                message = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(message, dict) and not message.get("content") and not message.get("tool_calls"):
                    raise ProviderError(
                        "backend returned empty assistant content",
                        backend=self.name,
                        status_code=response.status_code,
                        operation=endpoint,
                    )
            return body
        except ProviderError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(
                f"backend request failed: {type(exc).__name__}",
                backend=self.name,
                operation=endpoint,
            ) from exc
        finally:
            if own_client:
                client.close()

    def stream(self, payload: dict[str, Any]) -> Iterator[bytes]:
        """Pass an OpenAI-compatible SSE stream through without buffering it."""

        return self._stream_at("chat/completions", payload)

    def responses_stream(self, payload: dict[str, Any]) -> Iterator[bytes]:
        """Pass an OpenAI Responses SSE stream through without buffering it."""

        return self._stream_at("responses", payload)

    def _stream_at(self, endpoint: str, payload: dict[str, Any]) -> Iterator[bytes]:
        url = f"{self.base_url.rstrip('/')}/{endpoint}"
        own_client = self.client is None
        client = self.client or httpx.Client(timeout=60.0)
        response: Optional[httpx.Response] = None
        attempt = 0
        try:
            # Open the upstream stream before returning an iterator. This makes
            # an upstream 4xx/5xx catchable by FastAPI before it sends a 200
            # StreamingResponse header to the client.
            while True:
                try:
                    request = client.build_request("POST", url, json=payload, headers=self._headers())
                    response = client.send(request, stream=True)
                except httpx.HTTPError:
                    if not self._should_retry_cold_start(payload, status_code=None, attempt=attempt):
                        raise
                    self._wait_before_cold_start_retry(attempt)
                    attempt += 1
                    continue
                if response.status_code >= 400 and self._should_retry_cold_start(
                    payload, status_code=response.status_code, attempt=attempt
                ):
                    response.close()
                    response = None
                    self._wait_before_cold_start_retry(attempt)
                    attempt += 1
                    continue
                break
            if response.status_code >= 400:
                status_code = response.status_code
                detail = _provider_error_detail(response)
                response.close()
                response = None
                raise ProviderError(
                    f"backend returned HTTP {status_code}",
                    backend=self.name,
                    status_code=status_code,
                    operation=endpoint,
                    response_detail=detail,
                )

            def body() -> Iterator[bytes]:
                try:
                    if response.is_stream_consumed:
                        if response.content:
                            yield response.content
                    else:
                        for chunk in response.iter_raw():
                            if chunk:
                                yield chunk
                finally:
                    response.close()
                    if own_client:
                        client.close()

            return body()
        except ProviderError:
            if response is not None:
                response.close()
            if own_client:
                client.close()
            raise
        except (httpx.HTTPError, ValueError) as exc:
            if response is not None:
                response.close()
            if own_client:
                client.close()
            raise ProviderError(
                f"backend stream failed: {type(exc).__name__}",
                backend=self.name,
                operation=endpoint,
            ) from exc

    def health_check(self, *, timeout_seconds: float = 2.0) -> bool:
        own_client = self.client is None
        client = self.client or httpx.Client(timeout=timeout_seconds)
        try:
            response = client.get(
                f"{self.base_url.rstrip('/')}/../health",
                headers=self._headers(),
                timeout=timeout_seconds,
            )
            self.healthy = response.is_success
        except httpx.HTTPError:
            self.healthy = False
        finally:
            if own_client:
                client.close()
        return self.healthy


class LlamaCppBackend(Backend):
    """Named adapter for a local llama.cpp-compatible OpenAI server."""

    def __init__(
        self,
        *,
        name: str = "local-llama",
        base_url: str,
        models: Optional[list[ModelRecord]] = None,
        client: Optional[httpx.Client] = None,
        api_key: Optional[str] = None,
        on_demand_model_id: Optional[str] = None,
        supports_stream_usage: bool = True,
        cold_start_retry_attempts: int = 2,
        cold_start_retry_delay_seconds: float = 0.25,
    ) -> None:
        super().__init__(
            name=name,
            tier="local",
            base_url=base_url,
            models=models or [],
            client=client,
            api_key=api_key,
            on_demand_model_id=on_demand_model_id,
            supports_stream_usage=supports_stream_usage,
            cold_start_retry_attempts=cold_start_retry_attempts,
            cold_start_retry_delay_seconds=cold_start_retry_delay_seconds,
        )


class OpenAICompatibleBackend(Backend):
    """Configurable remote OpenAI-compatible backend; no provider SDK required."""

    def __init__(
        self,
        *,
        name: str,
        tier: Literal["cheap_remote", "premium_remote"],
        base_url: str,
        models: Optional[list[ModelRecord]] = None,
        enabled: bool = False,
        client: Optional[httpx.Client] = None,
        api_key: Optional[str] = None,
        supports_stream_usage: bool = True,
    ) -> None:
        super().__init__(
            name=name,
            tier=tier,
            base_url=base_url,
            models=models or [],
            enabled=enabled,
            client=client,
            api_key=api_key,
            supports_stream_usage=supports_stream_usage,
        )


def backend_status(backend: Backend) -> dict[str, Any]:
    return {
        "name": backend.name,
        "tier": backend.tier,
        "healthy": backend.healthy,
        "enabled": backend.enabled,
        "models": [
            {"id": model.id, "status": model.status}
            for model in backend.models
        ],
    }
