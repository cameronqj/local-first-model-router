# ADR 0012: Restrict the local classifier to routing risk

- **Status:** accepted
- **Date:** 2026-07-19

## Decision

The local ML layer owns one advisory question: does an otherwise policy-valid
request look routine enough to support a local candidate, or should it be
escalated/unknown? It does not infer privacy, capabilities, authorization,
health, or model quality. Those signals come from explicit request fields,
deterministic policy, backend state, and separate probes.

The default embedding implementation is a prompt-prefixed local k-nearest
neighbor artifact. Its calibration is fitted from the development split and
its fingerprint is recorded in route audits and evaluation artifacts. Held-out
cases are never used to fit the artifact or choose the production threshold.
The artifact records `k`; serving reads and validates that value, rejects an
artifact whose `k` exceeds its example count, and computes the fingerprint from
the validated contents. Training and serving share the same top-k vote and
per-label maximum-similarity margin calculation.

## Consequences

This makes the classifier’s failure domain small and measurable. A bad semantic
prediction can recommend escalation, but cannot override privacy, capability,
health, explicit model/provider overrides, or tool authority. The artifact and
its calibration must be regenerated when the embedding model, prompt prefixes,
development labels, or k value changes.
