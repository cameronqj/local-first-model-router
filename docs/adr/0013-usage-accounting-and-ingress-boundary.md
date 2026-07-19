# ADR 0013: Redacted usage accounting and optional ingress authentication

- **Status:** accepted
- **Date:** 2026-07-19

## Decision

For every attempted provider call, record a redacted `route_usage` event keyed
by the route trace. The event includes provider-reported input, output, total,
reasoning, and cache token fields when present; wall-clock route latency; and,
for streaming, time to first chunk. Normalize chat-completions and Responses
usage into the same schema. A successful response without provider usage is
recorded as `accounting_status=unreported`; it is never estimated from prompt
or response text. Provider failures retain a latency/error event so failed
routes do not disappear from the denominator.

Every usage event emits `cost_status=not_inferred` unless a future explicit
provider price table is configured. Evaluation summaries separate total,
local, and remote-only token buckets and report unavailable soft metrics such
as GPU utilization or energy as unavailable rather than inventing values.

The router supports an optional bearer token configured by environment-variable
name. When enabled it protects model discovery, diagnostics, and inference
routes while leaving `/health` available for process monitoring. The token is
not written to configuration or audit output. The tool-authority header remains
a trusted-ingress assertion and is not authentication.

## Consequences

Harness experiments can compare local and remote token traffic and identify
unaccounted routes without retaining request content. Token savings are still
not quality or dollar savings: local inference has machine cost, and provider
pricing is not inferred when no price table is configured.
