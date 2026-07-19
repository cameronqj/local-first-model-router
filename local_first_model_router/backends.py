"""OpenAI-compatible backend adapters; SDKs remain optional."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import httpx

from .catalog import ModelRecord
from .errors import ProviderError

BackendTier = Literal["local", "cheap_remote", "premium_remote"]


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

    def has_model(self, model_id: str) -> bool:
        return any(record.id == model_id for record in self.models)

    def model(self, model_id: Optional[str] = None) -> Optional[ModelRecord]:
        candidates = self.available_models()
        if model_id:
            match = next((record for record in candidates if record.id == model_id), None)
            if match is not None:
                return match
            return self._on_demand_model() if model_id == self.on_demand_model_id else None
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
        try:
            response = client.post(url, json=payload, headers=self._headers())
            if response.status_code >= 400:
                raise ProviderError(f"backend returned HTTP {response.status_code}", backend=self.name)
            body = response.json()
            if not isinstance(body, dict):
                raise ProviderError("backend returned a non-object response", backend=self.name)
            if endpoint == "chat/completions" and payload.get("stream") is not True:
                choices = body.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ProviderError("backend returned no choices", backend=self.name)
                message = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(message, dict) and not message.get("content") and not message.get("tool_calls"):
                    raise ProviderError("backend returned empty assistant content", backend=self.name)
            return body
        except ProviderError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"backend request failed: {type(exc).__name__}", backend=self.name) from exc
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
        try:
            # Open the upstream stream before returning an iterator. This makes
            # an upstream 4xx/5xx catchable by FastAPI before it sends a 200
            # StreamingResponse header to the client.
            request = client.build_request("POST", url, json=payload, headers=self._headers())
            response = client.send(request, stream=True)
            if response.status_code >= 400:
                status_code = response.status_code
                response.close()
                response = None
                raise ProviderError(f"backend returned HTTP {status_code}", backend=self.name)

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
            raise ProviderError(f"backend stream failed: {type(exc).__name__}", backend=self.name) from exc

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

    def __init__(self, *, name: str = "local-llama", base_url: str, models: Optional[list[ModelRecord]] = None, client: Optional[httpx.Client] = None, api_key: Optional[str] = None, on_demand_model_id: Optional[str] = None) -> None:
        super().__init__(name=name, tier="local", base_url=base_url, models=models or [], client=client, api_key=api_key, on_demand_model_id=on_demand_model_id)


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
    ) -> None:
        super().__init__(
            name=name,
            tier=tier,
            base_url=base_url,
            models=models or [],
            enabled=enabled,
            client=client,
            api_key=api_key,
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
