# local-first-model-router

[![CI](https://github.com/cameronqj/local-first-model-router/actions/workflows/ci.yml/badge.svg)](https://github.com/cameronqj/local-first-model-router/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Experimental prototype.** An OpenAI-compatible local-first inference router
that keeps routine, low-risk requests on local llama.cpp-compatible models when
policy, health, and measured capabilities permit, and escalates harder requests
to configured stronger backends.

> **Status: experimental, not production-ready. Use at your own risk.** This is
> research/evaluation code. Its guarantees are demonstrated by offline tests and
> bounded experiments, not by production hardening or a security audit. Review
> [known limitations](#known-limitations) before relying on it for anything
> sensitive.

## Known limitations

- **Per-turn sensitivity classification (cross-turn edge case).** Privacy is
  inferred from each request's own message text. A multi-turn session normally
  re-sends the message that carried the privacy phrase, so every turn stays
  local; but a harness turn that omits the original user message (e.g. certain
  auxiliary/continuation calls) can be classified `public` and, under a
  remote-enabled policy, egress. Session-sticky sensitivity ([ADR 0014](docs/adr/0014-session-sticky-privacy-sensitivity.md))
  mitigates this only when the harness supplies a stable session id; OpenCode
  does not. For a hard guarantee, set `policy.unknown_sensitivity_mode` to
  `local_only` (undeclared content stays local) and/or pass explicit
  sensitivity per request. See [ADR 0004](docs/adr/0004-privacy-and-remote-egress.md).
- Sensitivity/capability detection is phrase- and structure-based, not a PII
  scanner; it does not detect every kind of sensitive content.

## What it does

- serves `POST /v1/chat/completions`, `POST /v1/responses`, `GET /v1/models`, and `GET /health`;
- queries and normalizes standard llama.cpp `/v1/models` and router-mode `/models` inventories;
- uses deterministic fast paths plus a bounded, local-only advisory classifier;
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

The router is designed for a trusted loopback proof-of-concept boundary. Backend
URLs are configurable and are not enforced as loopback, so a misconfigured
`local` backend can point to a remote service. Ingress authentication is
optional, and request bodies currently have no configured size limit. Do not
expose this service directly to an untrusted network without an authenticated
reverse proxy and appropriate request-size limits.

## Evidence level and claim boundaries

The project remains experimental despite live-provider measurements; broader
task evaluations and production hardening are still required for stronger
claims. The checked-in suite demonstrates routing
contracts, policy precedence, normalization, redaction, and API behavior with
deterministic fakes and mock transports. It does not establish that a model is
intelligent, that a provider is interchangeable, or that routing improves
end-to-end task success. Model metadata is descriptive; capabilities must be
declared or measured explicitly, and performance probes do not claim quality.

### Current local evidence

On the checked-in 60-case synthetic fixture, Qwen3-0.6B Q8 produced valid JSON
on 60/60 cases but had 38.33% all-case accuracy and 92.5% unsafe
de-escalation. Qwen3-1.7B Q4 reached 58.33% accuracy and 60% unsafe
de-escalation. EmbeddingGemma 300M reached 58.33% nearest-prototype accuracy
with 2.5% baseline unsafe de-escalation and low-millisecond latency. The saved
run measured p50/p95 of 11.14/15.88 ms after a 49.98 ms prototype warm-up;
repeat warmed runs ranged roughly from 8/9 to 17/22 ms under local server load.
Metric semantics now separate deterministic policy from the embedding signal.
On the development fixture, deterministic policy produced 18 local routes, 9
remote routes, and 33 ambiguous cases; only 1 ambiguous case became an
embedding-supported local candidate. On the held-out fixture, the corresponding
counts were 10, 5, 15, and 0. Effective unsafe de-escalation was 0% on both
sets. These are fixture-specific measurements, not model rankings or quality
guarantees. Actual backend executions have now been measured; provider cost
savings have not. See the [experiment log](docs/experiment-log.md) and
redacted [evaluation artifacts](eval/results/).

The latest five-repeat OpenCode matrix tested the opt-in `aggressive_local`
profile with Qwopus and explicit execute authority. Local-route share was
0.8115 versus 0.2282 for the conservative baseline (3.56x); all 10 write and
execute tasks completed correctly on local routes with no unexpected side
effects, provider errors, timeouts, or unreported usage. This validates the
opt-in policy objective for that model and serving configuration, not a
universal quality or latency claim. See [ADR 0011](docs/adr/0011-aggressive-local-policy-profile-and-tool-authority.md)
and the [redacted result](eval/results/adr-0011-aggressive-local-execute-affinity-2026-07-19.json).

The prompt-prefixed development k-NN artifact later reached 96.67% risk
accuracy with 0 unsafe de-escalations on its 60-case development split and
100% with 0 unsafe de-escalations on the 30-case held-out split. Safe-local
coverage was only 13.33% and 3.33%, respectively. This is useful fixture
evidence, not a universal quality claim or a token-savings result.

The embedding classifier can use a prompt-redacted k-nearest-neighbor artifact
trained from the development fixture with `eval/train_embedding_knn.py`. It
uses `task: classification | query:` inputs, records an artifact fingerprint,
and treats missing or weak calibration as escalation. This is an advisory risk
signal, not a model-quality ranking.

`config.example.json` leaves `classifier.artifact_path` as `null` so the example
starts without generated local data; that mode uses the weak prefixed-prototype
bootstrap and the router's confidence gate escalates its uncertain signal. To
reproduce the measured k-NN result, train an artifact locally and wire its path:

```bash
python3 eval/train_embedding_knn.py --model MODEL --output eval/artifacts/embedding-knn.json
# set classifier.artifact_path to eval/artifacts/embedding-knn.json
```

The artifact directory is gitignored because embeddings are derived local
evaluation data.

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

The example configuration expects a local response model at
`http://localhost:8080/v1` and EmbeddingGemma at `:8803` for
ambiguous-request classification. Configure the actual local model ID and
endpoint for your machine; the classifier endpoint is separate from the
response backend. If the embedding endpoint is unavailable, ambiguous requests
fail safe rather than being silently downgraded. Qwen remains available as an
experimental generative classifier by setting
`classifier.kind` to `generative`.

The config file is provider-neutral and contains no secrets. Point
`api_key_env` at environment variables such as
`THIRD_PARTY_INFERENCE_KEY_1` and `THIRD_PARTY_INFERENCE_KEY_2`; keep those
values in a gitignored `.env` or the process environment. Indexed environment
configuration is also supported with `THIRD_PARTY_INFERENCE_BASE_URL_1`,
`THIRD_PARTY_MODEL_1`, and matching `_2` variables. Remote routing is disabled
by default. The local classifier endpoint must be a direct local model server;
it is not the router URL.

Routing profiles are configured under `policy` and default to
`"profile": "conservative"`. The opt-in `aggressive_local` profile may keep
measured-capability coding and explicitly authorized tool requests local. The
example configuration permits no local tool authority; `read_only` is the
lower-risk experiment, while `execute` requires an explicit trusted harness
header and matching `max_local_tool_authority` setting. `forced_premium` is an
A/B control, and `forced_local` is a diagnostic quality-ceiling mode that
rejects unauthorized tool requests. Tool-call capability and tool authority
are always separate decisions.

OpenAI-compatible clients usually do not have a standard field for tool
authority. For a trusted local harness, enable
`policy.trust_tool_authority_header` and configure the client once to send
`X-Local-First-Tool-Authority: read_only` (or `execute` when explicitly
approved). The header is bounded by `max_local_tool_authority`; it does not
grant authority by itself, and it is disabled by default. OpenCode provider
options can carry this header, so individual requests do not need a custom
`router.tool_authority` body field. Keep the router bound to a trusted network
boundary when using this opt-in.

Privacy sensitivity is normally inferred per request from that request's own
text, so a multi-turn harness that states a privacy phrase once and then
sends condensed follow-up turns without it can otherwise egress later turns
of the same conversation. To close that gap, the router pins a session to
the highest sensitivity it has ever seen for that session once any turn is
classified `private` or `confidential`; later turns cannot downgrade it. A
session is identified, in priority order, by an `X-Local-First-Session`
request header, the OpenAI-compatible top-level `user` field, or
`router.session_id`; with none present there is no session to pin. The
sticky map is bounded and content-free — it stores only a session id and a
sensitivity value, never message text — and is a bounded complement to, not
a replacement for, explicit sensitivity policy. See
[ADR 0014](docs/adr/0014-session-sticky-privacy-sensitivity.md).

See [.env.example](.env.example) for the provider-neutral variable names.

`serve` is a long-running process for coding harnesses. At startup it discovers
enabled model inventories, keeps authenticated HTTP clients for backend requests,
and exposes the OpenAI-compatible surface until the process receives its normal
shutdown signal. The example providers are disabled until you replace their
URLs/models and set `enabled` to `true`.

The example includes a disabled xAI Responses backend named `third-party-3`:
`https://api.x.ai/v1`, model `grok-4.5`, and key reference `XAI_KEY`. Enable it
only with an explicit remote policy and declare the `responses` capability.
The router does not infer Responses support from a provider name.

The local model is selected by configuration, not by model-name intelligence
ranking: `local.model` pins an ID when present; otherwise the first discovered
loaded or sleeping local model is used. The classifier is separately pinned by
`classifier.model` and defaults to local EmbeddingGemma on
`http://127.0.0.1:8803/v1`. Set `classifier.kind` to `generative` to use the
retained Qwen adapter experimentally. Discovery metadata is only descriptive,
so capability requirements still have to be declared or measured.

**Privacy-sensitive deployments should set `policy.unknown_sensitivity_mode`
to `local_only`** in their config (see the `policy` block in
[config.example.json](config.example.json), which ships with the
conservative `public` default). `public` mode classifies content only from
that request's own text via keyword matching and cannot detect every
sensitive payload, so callers should also set `router.sensitivity`
explicitly when appropriate. `local_only` is deliberately blunt: with no
positive privacy signal, every keyword-less request is treated as `private`
and pinned local, so expect materially less traffic to reach configured
cheap/premium backends once it is enabled — that coverage cost is the
trade-off for not silently egressing undetected sensitive content. Session
sticky sensitivity (above, ADR 0014) reduces but does not eliminate the
`public`-mode gap, since it still depends on some turn in the session
having tripped a keyword or explicit sensitivity marker. Optional bearer
ingress protection is configured with `security.ingress_token_env` and is
separate from the trusted tool-authority header.

Basic sanitized route logging is enabled by default for `serve`: route events
are written as JSONL to `router-audit.jsonl` and emitted at INFO level. The log
contains trace ID, intent, confidence, selected tier/model, reason code, and
fallback status—not prompts, secrets, full messages, or hidden reasoning. Use
`--log-level DEBUG` or `--debug` for additional sanitized diagnostics, and
`--audit-log-path /path/to/file.jsonl` to choose the local log path.

The API is compatible with ordinary OpenAI clients when their base URL points
to `http://127.0.0.1:9000/v1`. For OpenCode, configure its provider model as
`local-first-router/local-first-router`; this virtual ingress model enters
normal routing, while a real backend model ID remains an explicit override.
Clients using the OpenAI Responses API can use `/v1/responses`; the router
builds a routing-only view of `input` and preserves the provider's Responses
request and response shape. A backend must explicitly declare `responses`.
Streaming responses are passed through for compatible backends, and upstream
stream-open failures are returned as provider errors before response headers
are sent. The bounded OpenCode harness experiment is documented in the
[experiment log](docs/experiment-log.md); the execute-authority run completed
with tool-loop provider affinity and is retained as redacted evidence under
[`eval/results/`](eval/results/).
A request's explicit real backend `model` is treated as an override and is
never silently replaced by another model.

Minimal API smoke test after starting `serve`:

```bash
curl -sS http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"model":"local-first-router","messages":[{"role":"user","content":"Reply with one short greeting."}],"stream":false}'
```

For privacy-sensitive use, set
`policy.unknown_sensitivity_mode` to `local_only`; the example configuration
uses the less restrictive `public` default for broader routing coverage.

Provider-reported token usage is recorded as redacted `route_usage` audit events
when an upstream response includes usage. Missing usage is reported as
unaccounted; the router does not estimate tokens from raw prompts.

The default `policy.sensitivity_detector` is `keyword`. The optional local
Presidio detector can be enabled with `sensitivity_detector: "presidio"` after
installing `python3 -m pip install -e ".[presidio]"` and a local spaCy language
model. Presidio is advisory: explicit sensitivity and deterministic policy
remain authoritative. If the optional detector is selected but cannot
initialize, the router fails closed rather than silently reverting to keyword
matching. It is not enabled by default and must be measured on a synthetic PII
fixture before any deployment default changes.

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
