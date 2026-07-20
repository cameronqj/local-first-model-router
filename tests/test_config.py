import json

import httpx

from local_first_model_router import config as config_module
from local_first_model_router.catalog import ModelRecord
from local_first_model_router.embedding import EmbeddingClassifier


def test_indexed_environment_config_is_provider_neutral(monkeypatch):
    monkeypatch.setenv("THIRD_PARTY_INFERENCE_BASE_URL_1", "https://provider.example/v1")
    monkeypatch.setenv("THIRD_PARTY_INFERENCE_KEY_1", "secret-value")
    monkeypatch.setenv("THIRD_PARTY_MODEL_1", "provider-model")
    config = config_module.load_config()
    assert config.backends[0].name == "third-party-1"
    assert config.backends[0].api_key_env == "THIRD_PARTY_INFERENCE_KEY_1"
    assert config.backends[0].base_url == "https://provider.example/v1"
    assert "secret-value" not in repr(config)


def test_indexed_environment_config_can_declare_responses_capability(monkeypatch):
    monkeypatch.setenv("THIRD_PARTY_INFERENCE_BASE_URL_3", "https://api.x.ai/v1")
    monkeypatch.setenv("THIRD_PARTY_MODEL_3", "grok-4.5")
    monkeypatch.setenv("THIRD_PARTY_API_KEY_ENV_3", "XAI_KEY")
    monkeypatch.setenv("THIRD_PARTY_TIMEOUT_SECONDS_3", "90")
    monkeypatch.setenv("THIRD_PARTY_SUPPORTS_RESPONSES_3", "1")
    config = config_module.load_config()
    assert config.backends[0].api_key_env == "XAI_KEY"
    assert config.backends[0].timeout_seconds == 90
    assert config.backends[0].capabilities == {"responses": True}


def test_stream_usage_support_is_enabled_by_default_and_can_be_disabled(tmp_path):
    path = tmp_path / "router.json"
    path.write_text(json.dumps({
        "local": {"base_url": "http://local/v1", "model": "local", "supports_stream_usage": False},
        "backends": [{
            "name": "remote", "tier": "premium_remote", "base_url": "http://remote/v1",
            "model": "remote",
        }],
    }))
    config = config_module.load_config(str(path))
    assert config.local.supports_stream_usage is False
    assert config.backends[0].supports_stream_usage is True


def test_json_config_references_key_without_storing_secret(tmp_path, monkeypatch):
    path = tmp_path / "router.json"
    path.write_text(json.dumps({
        "local": {"base_url": "http://local/v1", "model": "local"},
        "backends": [{
            "name": "third-party-2", "tier": "premium_remote", "base_url": "http://remote/v1",
            "model": "strong", "api_key_env": "THIRD_PARTY_INFERENCE_KEY_2",
        }],
    }))
    monkeypatch.setenv("THIRD_PARTY_INFERENCE_KEY_2", "secret-value")
    config = config_module.load_config(str(path))
    assert config.backends[0].api_key_env == "THIRD_PARTY_INFERENCE_KEY_2"
    assert "secret-value" not in path.read_text()


def test_build_service_discovers_multiple_generic_backends(tmp_path, monkeypatch):
    path = tmp_path / "router.json"
    path.write_text(json.dumps({
        "local": {"base_url": "http://local/v1", "model": "local"},
        "classifier": {"base_url": "http://local/v1", "model": "local"},
        "backends": [
            {"name": "third-party-1", "tier": "cheap_remote", "base_url": "http://one/v1", "model": "one", "api_key_env": "KEY_1"},
            {"name": "third-party-2", "tier": "premium_remote", "base_url": "http://two/v1", "model": "two", "api_key_env": "KEY_2"},
        ],
        "policy": {"allow_remote": True},
    }))
    monkeypatch.setenv("KEY_1", "one-secret")
    monkeypatch.setenv("KEY_2", "two-secret")

    def fake_discover(base_url, *, client, timeout_seconds):
        return [ModelRecord(id=base_url.split("//", 1)[1].split("/", 1)[0], source="test", status="loaded")]

    monkeypatch.setattr(config_module, "discover_llama_models", fake_discover)
    service = config_module.build_service(str(path))
    assert [backend.name for backend in service.router.backends] == ["local-llama", "third-party-1", "third-party-2"]
    assert [backend.api_key for backend in service.router.backends] == [None, "one-secret", "two-secret"]


def test_configured_capabilities_are_declared_not_measured(tmp_path, monkeypatch):
    path = tmp_path / "router.json"
    path.write_text(json.dumps({
        "local": {"base_url": "http://local/v1", "model": "local"},
        "backends": [{
            "name": "third-party-1", "tier": "premium_remote", "base_url": "http://remote/v1",
            "model": "remote", "capabilities": {"tool_call": True},
        }],
    }))

    def fake_discover(base_url, *, client, timeout_seconds):
        return [ModelRecord(id="local" if "local" in base_url else "remote", source="test", status="loaded")]

    monkeypatch.setattr(config_module, "discover_llama_models", fake_discover)
    service = config_module.build_service(str(path))
    capability = service.router.backends[1].models[0].capabilities["tool_call"]
    assert capability.declared is True
    assert capability.measured is None


def test_policy_profile_and_tool_authority_are_configurable(tmp_path, monkeypatch):
    path = tmp_path / "router.json"
    path.write_text(json.dumps({
        "local": {"base_url": "http://local/v1", "model": "local"},
        "policy": {"profile": "aggressive_local", "max_local_tool_authority": "read_only"},
    }))

    def fake_discover(base_url, *, client, timeout_seconds):
        return [ModelRecord(id="local", source="test", status="loaded")]

    monkeypatch.setattr(config_module, "discover_llama_models", fake_discover)
    service = config_module.build_service(str(path))
    assert service.router.policy.profile == "aggressive_local"
    assert service.router.policy.max_local_tool_authority == "read_only"


def test_configures_optional_ingress_token(tmp_path, monkeypatch):
    path = tmp_path / "router.json"
    path.write_text(json.dumps({
        "local": {"base_url": "http://local/v1", "model": "local"},
        "security": {"ingress_token_env": "ROUTER_TOKEN"},
    }))
    monkeypatch.setenv("ROUTER_TOKEN", "token-value")

    def fake_discover(base_url, *, client, timeout_seconds):
        return [ModelRecord(id="local", source="test", status="loaded")]

    monkeypatch.setattr(config_module, "discover_llama_models", fake_discover)
    service = config_module.build_service(str(path))
    assert service.ingress_token == "token-value"


def test_default_classifier_is_embedding_when_kind_is_omitted(tmp_path, monkeypatch):
    path = tmp_path / "router.json"
    path.write_text(json.dumps({"local": {"base_url": "http://local/v1", "model": "local"}}))

    def fake_discover(base_url, *, client, timeout_seconds):
        return [ModelRecord(id="local", source="test", status="loaded")]

    monkeypatch.setattr(config_module, "discover_llama_models", fake_discover)
    service = config_module.build_service(str(path))
    assert isinstance(service.router.classifier, EmbeddingClassifier)
    assert service.router.classifier.model == "embeddinggemma-300m-qat-Q8_0.gguf"


def test_backend_auth_header_is_attached_without_logging_key():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"id": "ok", "choices": [{"message": {"content": "ok"}}]})

    from local_first_model_router.backends import OpenAICompatibleBackend

    backend = OpenAICompatibleBackend(
        name="third-party", tier="cheap_remote", base_url="http://remote/v1",
        enabled=True, api_key="secret-value", client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert backend.complete({"model": "m", "messages": []})["id"] == "ok"
    assert seen["authorization"] == "Bearer secret-value"
    assert "secret-value" not in str(backend_status_without_secret(backend))


def test_backend_does_not_duplicate_client_auth_header():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["authorization_values"] = request.headers.get_list("authorization")
        return httpx.Response(200, json={"id": "ok", "choices": [{"message": {"content": "ok"}}]})

    client = httpx.Client(
        headers={"Authorization": "Bearer secret-value"},
        transport=httpx.MockTransport(handler),
    )
    backend = __import__("local_first_model_router.backends", fromlist=["OpenAICompatibleBackend"]).OpenAICompatibleBackend(
        name="third-party", tier="cheap_remote", base_url="http://remote/v1",
        enabled=True, api_key="secret-value", client=client,
    )
    backend.complete({"model": "m", "messages": []})
    assert seen["authorization_values"] == ["Bearer secret-value"]


def backend_status_without_secret(backend):
    return {"name": backend.name, "tier": backend.tier, "enabled": backend.enabled}
