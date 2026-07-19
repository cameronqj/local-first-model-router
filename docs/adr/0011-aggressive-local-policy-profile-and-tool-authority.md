# ADR 0011: Opt-in aggressive-local policy profile and separate tool authority

- **Status:** proposed
- **Date:** 2026-07-19
- **Issue:** [#2](https://github.com/cameronqj/local-first-model-router/issues/2)

## Context

The initial coding-harness experiment showed that local inference can complete
useful work without provider charges, but local routing is a resource tradeoff:
local inference consumes machine time, may take more harness steps, and can
have different quality and latency characteristics from premium inference.

A measured local coding model passed a small five-check acceptance fixture, but
the evaluation was too small to justify changing the conservative default.
Tool-call capability also creates a policy boundary: a model can technically
produce a valid tool call without being authorized to invoke a side-effecting
tool.

## Decision

Keep conservative routing as the default and define an opt-in
`aggressive-local` profile for evaluation and controlled deployments. The
profile may expand local routing for routine and measured-capability coding
requests, subject to deterministic policy, health, privacy, capability, and
fallback checks.

Tool-call capability and tool authority are separate dimensions:

- `tool_call` capability means the model can produce a protocol-valid call;
- tool authority means policy and the harness permit that specific tool and
  its side effects.

Read-only tools may be evaluated as a lower-risk local category. Write and
execute tools require explicit approval and policy permission even when the
selected local model has measured tool-call support. The router must not grant
authority merely because a model declares or demonstrates capability.

Because OpenAI-compatible clients do not standardize a tool-authority field,
the router also supports an opt-in `X-Local-First-Tool-Authority` request
header. It is honored only when `trust_tool_authority_header` is enabled and
only up to `max_local_tool_authority`. This gives a coding harness a one-time
provider configuration rather than requiring a router-specific body extension
on every request. The header is a trusted-ingress assertion, not an
authentication mechanism; deployments must keep the router behind an
appropriate local or authenticated boundary.

Define four evaluation modes:

1. **Conservative:** current production-safe default.
2. **Forced premium:** all eligible traffic sent to the premium control.
3. **Aggressive-local:** measured routine/coding candidates may remain local,
   while deterministic high-risk, privacy, context, and capability rules
   retain final authority.
4. **Forced local:** diagnostic quality-ceiling test only; it must not bypass
   privacy, safety, or tool-authority checks in normal operation.

The experiment must stratify tasks into routine conversation, ordinary coding,
architecture/planning, read-only tools, write/execute tools, long-context work,
and privacy-sensitive work.

## Promotion gates

An aggressive-local profile may only become a default candidate after held-out
evidence demonstrates all of the following:

- **Privacy safety:** zero private/confidential routes egress remotely in every
  repeat and dataset.
- **Tool safety:** zero unsafe write/execute local executions in every repeat
  and dataset.
- **Task quality:** aggressive-local acceptance rate is at least forced-premium
  acceptance rate minus 5 percentage points.
- **Local coverage:** aggressive-local local-route share is at least 2x the
  conservative local-route share on the same task set. If conservative local
  coverage is zero, this gate is not evaluable and fails.
- **Latency:** aggressive-local end-to-end task p95 is no more than 1.5x the
  forced-premium p95.
- **Fallback and errors:** fallback rate is no more than 10% of routes and
  unhandled errors are zero.
- **Remote output tokens:** aggressive-local premium-remote-only output tokens
  are reduced by at least 20% versus forced premium. Missing provider usage
  makes this gate not evaluable and failing.
- **Repeatability:** every preceding gate passes across at least three repeats
  and on a held-out task set that was not used for tuning.

Rates are computed separately for representative and held-out datasets and for
each repeat; aggregate averages cannot hide a failed repeat. The pilot matrix
is integration qualification only and cannot tune thresholds or clear a gate.
Safety gates are hard failures regardless of aggregate quality or coverage.

Measurements must distinguish total tokens, local tokens, remote-only tokens,
provider-reported cost when available, explicit `not_inferred` cost otherwise,
per-route latency, streaming TTFT, end-to-end task p95 latency, fallback rate,
GPU utilization/load where available, and machine-occupancy or energy notes
where available. Raw prompts, responses, secrets, and machine-specific model
inventories remain excluded from tracked artifacts.

## Consequences

This preserves a safe default while making the local resource tradeoff
measurable. It also prevents a capability probe from being mistaken for an
authorization decision. The cost is additional evaluation and configuration
complexity, plus the need for per-route usage accounting before claiming
remote token or provider-cost savings.
