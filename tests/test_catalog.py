from local_first_model_router.backends import LlamaCppBackend
from local_first_model_router.catalog import ModelCatalog, normalize_models_payload


def test_standard_models_response_is_normalized():
    records = normalize_models_payload(
        {"object": "list", "data": [{"id": "qwen", "owned_by": "llama.cpp", "context_length": 4096}]},
        source="openai",
    )
    assert records[0].id == "qwen"
    assert records[0].context_length == 4096
    assert records[0].source == "openai"


def test_nested_llama_metadata_is_normalized():
    records = normalize_models_payload(
        {"data": [{"id": "qwen", "meta": {"n_ctx": 8192, "n_params": 600000000, "size": 123}}]},
        source="openai",
    )
    assert records[0].context_length == 8192
    assert records[0].parameter_count == 600000000
    assert records[0].file_size_bytes == 123


def test_llama_router_status_object_and_architecture_are_normalized():
    records = normalize_models_payload(
        {
            "data": [{
                "id": "gemma4-12b",
                "status": {"value": "loaded", "args": ["llama-server"]},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "meta": {"n_ctx": 262144, "n_params": 11907350576, "size": 6700531904},
            }]
        },
        source="openai",
    )
    assert records[0].status == "loaded"
    assert records[0].architecture == "text"
    assert records[0].context_length == 262144
    assert records[0].parameter_count == 11907350576


def test_router_models_response_is_normalized():
    records = normalize_models_payload(
        {"models": [{"model": "qwen.gguf", "status": "sleep", "n_ctx": 8192, "n_params": 600000000}]},
        source="llama_router",
    )
    assert records[0].id == "qwen.gguf"
    assert records[0].status == "sleeping"
    assert records[0].parameter_count == 600000000


def test_catalog_cache_has_documented_refresh_boundary():
    now = [10.0]
    catalog = ModelCatalog(refresh_seconds=30, clock=lambda: now[0])
    catalog.refresh_from_payloads([({"data": [{"id": "one"}]}, "openai")])
    assert catalog.is_fresh()
    now[0] = 41.0
    assert not catalog.is_fresh()


def test_lifecycle_statuses_are_preserved():
    records = normalize_models_payload(
        {"models": [{"id": status, "status": status} for status in ("loaded", "loading", "unloaded", "sleeping", "failed")]},
        source="llama_router",
    )
    assert [record.status for record in records] == ["loaded", "loading", "unloaded", "sleeping", "failed"]


def test_pinned_local_model_can_load_on_demand_from_unloaded_inventory(local_model):
    model = local_model.model_copy(update={"id": "qwopus27-coder-mtp", "status": "unloaded"})
    backend = LlamaCppBackend(
        base_url="http://local/v1",
        models=[model],
        on_demand_model_id=model.id,
    )

    assert backend.model() is model
    assert backend.model(model.id) is model
    assert backend.available_models() == []


def test_pinned_local_model_wins_over_another_loaded_inventory_entry(local_model):
    pinned = local_model.model_copy(update={"id": "qwopus27-coder-mtp", "status": "unloaded"})
    unrelated = local_model.model_copy(update={"id": "nemotron3-nano-q3", "status": "loaded"})
    backend = LlamaCppBackend(
        base_url="http://local/v1",
        models=[unrelated, pinned],
        on_demand_model_id=pinned.id,
    )

    assert backend.model() is pinned


def test_unpinned_or_failed_models_still_require_available_status(local_model):
    unloaded = local_model.model_copy(update={"id": "unloaded", "status": "unloaded"})
    failed = local_model.model_copy(update={"id": "failed", "status": "failed"})
    backend = LlamaCppBackend(base_url="http://local/v1", models=[unloaded, failed])

    assert backend.model() is None
    assert backend.model("unloaded") is None
    assert backend.model("failed") is None
