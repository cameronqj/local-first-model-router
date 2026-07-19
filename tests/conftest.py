from __future__ import annotations

import httpx
import pytest

from local_first_model_router.backends import LlamaCppBackend, OpenAICompatibleBackend
from local_first_model_router.catalog import CapabilityInfo, ModelRecord


@pytest.fixture
def local_model() -> ModelRecord:
    return ModelRecord(
        id="local-model",
        source="llama.cpp",
        status="loaded",
        context_length=8192,
        parameter_count=600_000_000,
        file_size_bytes=700_000_000,
        architecture="qwen2",
        capabilities={
            "structured_output": CapabilityInfo(declared=True),
            "tool_call": CapabilityInfo(declared=True),
            "long_context": CapabilityInfo(declared=True),
        },
    )


@pytest.fixture
def remote_model() -> ModelRecord:
    return ModelRecord(
        id="remote-model",
        source="remote",
        status="loaded",
        context_length=128000,
        capabilities={
            "responses": CapabilityInfo(measured=True),
            "structured_output": CapabilityInfo(measured=True),
            "tool_call": CapabilityInfo(measured=True),
            "long_context": CapabilityInfo(measured=True),
        },
    )


@pytest.fixture
def local_backend(local_model: ModelRecord) -> LlamaCppBackend:
    return LlamaCppBackend(base_url="http://local/v1", models=[local_model])


@pytest.fixture
def remote_backend(remote_model: ModelRecord) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        name="remote", tier="premium_remote", base_url="http://remote/v1", models=[remote_model], enabled=True
    )


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))
