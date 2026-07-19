# Architecture

```text
OpenAI-compatible client
          |
          v
local-first-model-router
          |
          +--> explicit override and hard policy
          |
          +--> deterministic fast path
          |
          +--> direct local embedding signal (advisory, ambiguous only)
          |
          +--> validated advisory RiskDecision
                    |
                    +--> normalized internal RoutingDecision
          |
          +--> deterministic backend selection + sanitized audit
                    |
                    +--> local llama.cpp backend
                    +--> cheap OpenAI-compatible backend
                    +--> premium/planning backend
```

## Responsibilities

- `api.py` owns the small FastAPI surface and preserves OpenAI Chat Completions
  and Responses request/response bodies while adding safe route headers. It
  also supports structured capability parsing and an explicitly enabled client tool-authority header for
  harnesses that cannot add router-specific request fields. The configurable virtual routing
  model alias lets clients such as OpenCode provide a model ID without
  bypassing normal routing; real backend IDs remain explicit overrides.
  It also owns session-sticky privacy sensitivity: a bounded, content-free
  in-memory map from an opaque session id to the highest sensitivity seen so
  far, elevated once per request before routing and never downgraded
  (ADR 0014). This closes a gap that per-request-only sensitivity inference
  cannot: a multi-turn session can state a privacy phrase once and omit it
  from later, condensed turns.
- `config.py` owns provider-neutral JSON/environment configuration, indexed
  credential references, startup discovery, and persistent service construction.
- `backends.py` owns the provider boundary. It sends OpenAI-compatible JSON and
  classifies upstream failures as provider errors. It does not repair tool calls.
- `catalog.py` owns normalized descriptive metadata, cache age, and llama.cpp
  discovery. It does not infer model quality from IDs.
- `embedding.py` owns the default local prefixed k-NN signal and calibration
  fingerprint. It can support a local candidate or recommend escalation; it
  cannot override deterministic policy. `classifier.py` retains the optional Qwen
  generative adapter with a small strict `RiskDecision` contract. Both are
  direct local endpoints with no tools and never target this router.
- `routing.py` owns fast paths, classifier fallback, capability filtering,
  privacy, health, override precedence, and backend selection.
- `policy.py` owns reusable privacy and policy predicates.
- `probes.py` and `metrics.py` own measured performance evidence. They do not
  mark a model capable or successful by implication.
- `audit.py` owns sanitized trace and provider-usage records. Request content
  is not stored. Route records include effective tool authority and classifier
  fingerprint; usage records contain only normalized token counts.

## Policy precedence

1. Explicit model override, if present.
2. Privacy and remote-egress restrictions.
3. Required capability checks against explicit declared/measured fields.
4. Backend health and loaded/sleeping availability.
5. Deterministic fast-path classification.
6. Direct local embedding classification only when the request is ambiguous.
7. Confidence threshold and safe escalation.
8. Configured cost/latency/quality tier policy and bounded fallback.

The implementation returns an error instead of silently violating a higher
precedence rule. A model with unknown required capability is not eligible.
Client-declared tool authority is accepted only when the policy explicitly
trusts the header, and it can never exceed the configured local authority
ceiling. This is an integration assertion, not model capability evidence.

## Model discovery semantics

The catalog tries the standard `/v1/models` response and llama.cpp router-mode
`/models` inventory. Statuses are normalized to `loaded`, `loading`, `unloaded`,
`sleeping`, `unavailable`, or `failed`. The default cache TTL is 30 seconds.
Discovery metadata is not a capability probe; measured fields are updated only
by probes/evaluations.

## API boundary

The first public surface is intentionally narrow: `/v1/chat/completions`,
`/v1/responses`, `/v1/models`, `/health`, and sanitized routing diagnostics.
Responses `input` is converted into a routing-only message view; the original
request is passed to the selected Responses-capable backend. Streaming is
passed through as an SSE byte stream when requested and supported by the
selected backend; usage is recorded only when an upstream usage event is
present. The router does not attempt to reconstruct streaming tool calls.

## Persistent runtime configuration

Providers are named entries with a tier, OpenAI-compatible base URL, optional
model pin, and an `api_key_env` reference. Secret values are resolved only from
the process environment or a gitignored `.env`; they are never stored in the
JSON config, catalog, or route audit. The runtime can carry multiple cheap and
premium providers without provider-specific CLI flags.

For local selection, `local.model` is an explicit model pin. If it is omitted,
the first discovered local model with `loaded` or `sleeping` status is selected.
The default classifier is the separately pinned local EmbeddingGemma endpoint;
the retained generative adapter is selected with `classifier.kind=generative`.
No model name is treated as an intelligence ranking.

Persistent serving writes sanitized route events to a local JSONL file by
default. Debug mode increases operational diagnostics only; it does not enable
raw prompt or response capture. An optional environment-backed bearer token can
protect inference, model discovery, and diagnostics while `/health` remains
public.
