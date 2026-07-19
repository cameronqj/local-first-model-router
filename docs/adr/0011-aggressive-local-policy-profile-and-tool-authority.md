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

- no privacy or high-risk policy violations;
- no unsafe write/execute actions;
- acceptable task-pass-rate delta versus forced premium;
- materially higher local coverage;
- acceptable p95 latency and fallback/error rate;
- measurable reduction in remote-only provider usage or cost;
- repeatability across representative and held-out tasks.

Measurements must distinguish total tokens, local tokens, remote-only tokens,
estimated provider cost, local inference time, p95 latency, fallback rate, GPU
utilization/load where available, and machine-occupancy or energy notes where
available. Raw prompts, responses, secrets, and machine-specific model
inventories remain excluded from tracked artifacts.

## Consequences

This preserves a safe default while making the local resource tradeoff
measurable. It also prevents a capability probe from being mistaken for an
authorization decision. The cost is additional evaluation and configuration
complexity, plus the need for per-route usage accounting before claiming
remote token or provider-cost savings.
