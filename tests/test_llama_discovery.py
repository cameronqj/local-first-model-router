import httpx

from local_first_model_router.catalog import discover_llama_models


def test_standard_and_router_discovery_are_attempted():
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "loaded"}]})
        return httpx.Response(200, json={"models": [{"id": "sleeping", "status": "sleeping"}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    records = discover_llama_models("http://llama/v1", client=client)
    assert paths == ["/v1/models", "/models"]
    assert {record.id for record in records} == {"loaded", "sleeping"}
