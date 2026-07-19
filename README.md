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

To serve persistently in front of a local llama.cpp-compatible server:

```bash
local-first-model-router serve --config config.example.json
```

The config file is provider-neutral and contains no secrets. Point
`api_key_env` at environment variables such as
`THIRD_PARTY_INFERENCE_KEY_1` and `THIRD_PARTY_INFERENCE_KEY_2`; keep those
values in a gitignored `.env` or the process environment. Indexed environment
configuration is also supported with `THIRD_PARTY_INFERENCE_BASE_URL_1`,
`THIRD_PARTY_MODEL_1`, and matching `_2` variables. Remote routing is disabled
by default. The local classifier endpoint must be a direct local model server;
it is not the router URL.

See [.env.example](.env.example) for the provider-neutral variable names.

`serve` is a long-running process for coding harnesses. At startup it discovers
enabled model inventories, keeps authenticated HTTP clients for backend requests,
and exposes the OpenAI-compatible surface until the process receives its normal
shutdown signal. The example providers are disabled until you replace their
URLs/models and set `enabled` to `true`.

Basic sanitized route logging is enabled by default for `serve`: route events
are written as JSONL to `router-audit.jsonl` and emitted at INFO level. The log
contains trace ID, intent, confidence, selected tier/model, reason code, and
fallback status—not prompts, secrets, full messages, or hidden reasoning. Use
`--log-level DEBUG` or `--debug` for additional sanitized diagnostics, and
`--audit-log-path /path/to/file.jsonl` to choose the local log path.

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
The reusable classifier evaluation lives in [eval/](eval/).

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
