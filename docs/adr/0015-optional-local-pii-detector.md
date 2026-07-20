# ADR 0015: Optional local PII detector as an advisory policy signal

- **Status:** proposed
- **Date:** 2026-07-19

## Context

Keyword sensitivity inference cannot detect undeclared PII reliably. A local
Presidio analyzer can provide a stronger advisory signal, but it introduces an
optional NLP dependency, model setup, latency, and its own false-positive and
false-negative behavior. The existing deterministic privacy policy must remain
the authority for egress decisions.

## Decision

The router supports `policy.sensitivity_detector` with two values:

- `keyword` (default): retain the hermetic keyword detector;
- `presidio` (opt-in): run Presidio's `AnalyzerEngine` in-process and elevate
  detected PII to `private`.

Explicit per-request sensitivity remains authoritative. Presidio can elevate
an inferred request but never downgrades an explicit or previously elevated
sensitivity. Deterministic policy, capability checks, and egress rules remain
authoritative after the advisory signal is applied.

Presidio is an optional `.[presidio]` dependency and is not required by the
core suite. It is a local library, not a detector service, and adds no network
egress. Selecting it without an installed package or local NLP model fails
service initialization. A runtime detector failure rejects the affected
request with a sanitized `sensitivity_detector_unavailable` error rather than
falling back silently or sending the request remotely.

Presidio must be evaluated against a synthetic PII fixture before any change
to the default detector. The default remains `keyword` until measured evidence
justifies reconsideration.

## Consequences

This adds an opt-in privacy signal without changing the policy boundary or
making a third-party detector an authority. Operators accept additional
dependency/model installation and local latency when enabling it. Hermetic
tests inject a fake detector; optional integration tests measure the installed
Presidio path separately. Caching remains a separate future decision and is
deferred until provider usage accounting is complete.
