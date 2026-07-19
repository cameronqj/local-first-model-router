# local-first-model-router

[![CI](https://github.com/cameronqj/local-first-model-router/actions/workflows/ci.yml/badge.svg)](https://github.com/cameronqj/local-first-model-router/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Experimental prototype.** An OpenAI-compatible local-first inference router
that keeps routine, low-risk requests on local llama.cpp-compatible models when
policy, health, and measured capabilities permit, and escalates harder requests
to configured stronger backends.

## What it does

- serves `POST /v1/chat/completions`, `GET /v1/models`, and `GET /health`;
- queries and normalizes standard llama.cpp `/v1/models` and router-mode `/models` inventories;
- uses deterministic fast paths plus a bounded, local-only Pydantic-validated classifier;
- applies explicit overrides, privacy, capability, health, confidence, and fallback policy;
- supports a local llama.cpp-compatible backend and configurable OpenAI-compatible remote backends;
- records sanitized route traces with a trace ID and reason code; and
- measures transport performance separately from declared metadata and model quality.

The classifier is a risk detector, not an oracle. Deterministic policy always
has final authority, and the classifier is called directly at its configured
local endpoint rather than through this router.

## What it does not do

This project does not rank universal model intelligence, guarantee task quality,
execute tools, own an agent loop, repair local-model tool-call shapes, log raw
prompts by default, or silently send sensitive traffic to a remote provider.
It preserves the requested model for explicit model overrides and returns a
clear error when no safe backend is available.

## Evidence level and claim boundaries

The project is experimental until live-provider measurements and broader task
evaluations justify stronger claims. The checked-in suite demonstrates routing
contracts, policy precedence, normalization, redaction, and API behavior with
deterministic fakes and mock transports. It does not establish that a model is
intelligent, that a provider is interchangeable, or that routing improves
end-to-end task success. Model metadata is descriptive; capabilities must be
declared or measured explicitly, and performance probes do not claim quality.

Initial build tracking: [GitHub Issue #1](https://github.com/cameronqj/local-first-model-router/issues/1).

## Quick start

```bash
python3 -m pip install -e ".[dev]"
make demo
```

To serve in front of a local llama.cpp-compatible server:

```bash
local-first-model-router serve \
  --local-base-url http://127.0.0.1:8080/v1 \
  --local-model 'Qwen/Qwen3-0.6B-GGUF:Q8_0' \
  --classifier-base-url http://127.0.0.1:8080/v1 \
  --classifier-model 'Qwen/Qwen3-0.6B-GGUF:Q8_0'
```

Remote routing is disabled by default. Configure `--remote-base-url` and add
`--allow-remote` only when egress is intended. The local classifier endpoint
must be a direct local model server; it is not the router URL.

The API is compatible with ordinary OpenAI clients when their base URL points
to `http://127.0.0.1:9000/v1`. A request's explicit `model` is treated as an
override and is never silently replaced by another model.

## Development

```bash
make dev       # editable install with test/lint dependencies
make test      # offline deterministic tests
make lint      # Ruff
make check     # Ruff + pytest
make demo      # offline routing behavior
```

See [testing and evaluation](docs/testing.md) for live measurement boundaries.

## Documentation

- [Constitution](docs/constitution.md)
- [Architecture](docs/architecture.md)
- [Testing and evaluation](docs/testing.md)
- [Experiment log](docs/experiment-log.md)
- [Decision records](docs/adr/)

## Related projects

- [`structured-output-agent`](https://github.com/cameronqj/structured-output-agent) owns schema-enforced agent responses and explicit tool execution; this router does not.
- [`local-tool-proxy`](https://github.com/cameronqj/local-tool-proxy) repairs malformed local-model tool-call protocol shapes; this router does not duplicate that layer.
- [`agent-cockpit`](https://github.com/cameronqj/agent-cockpit) is a repo-native delivery control plane, not a runtime dependency here.

## License

MIT. See [LICENSE](LICENSE).
