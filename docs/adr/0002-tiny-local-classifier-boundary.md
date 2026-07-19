# ADR 0002: Keep the tiny classifier local and advisory

- Status: accepted
- Date: 2026-07-18

## Decision

The routing classifier uses a direct configured local OpenAI-compatible endpoint,
small bounded context/output, no tools, strict schema validation, and a timeout.
It is never submitted to this router and cannot select itself. Deterministic
fake classifiers are used in tests.

## Rationale

Routing the router's own classifier would create recursion, hide availability
failures, and make privacy guarantees circular. Advisory output is useful only
after hard policy checks and safe fallback handling.
