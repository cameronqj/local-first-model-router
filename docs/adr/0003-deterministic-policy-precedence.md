# ADR 0003: Deterministic policy has final authority

- Status: accepted
- Date: 2026-07-18

## Decision

Selection precedence is explicit override, privacy/egress, capabilities, health,
fast path, classifier, confidence, tier policy, and bounded fallback. The
classifier cannot authorize remote egress, override a requested model, or make
unknown capability safe.

## Consequences

The implementation may escalate more often than a model would prefer. That is an
intentional false-de-escalation safeguard and is observable through reason codes.
