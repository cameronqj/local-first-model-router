# ADR 0007: Use bounded, policy-permitted fallback

- Status: accepted
- Date: 2026-07-18

## Decision

Fallback considers only configured tiers, explicit egress permission, health,
availability, and known required capabilities. Premium requests do not downgrade
by default. Classifier failure or low confidence escalates safely and returns a
clear `no_safe_backend` error when the permitted stronger backend is unavailable.

## Consequences

Availability is not silently purchased with a privacy or quality violation.
Applications may configure a less conservative fallback when they accept that
tradeoff.
