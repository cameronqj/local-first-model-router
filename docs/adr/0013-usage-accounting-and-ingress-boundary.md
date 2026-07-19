# ADR 0013: Redacted usage accounting and optional ingress authentication

- **Status:** accepted
- **Date:** 2026-07-19

## Decision

For each completed route, record provider-reported input, output, total,
reasoning, and cache token fields when present. Normalize chat-completions and
Responses usage into a redacted `route_usage` event keyed by the route trace.
Streaming usage is recorded when an upstream usage event is present; missing
usage remains explicitly unaccounted rather than estimated from the prompt.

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
