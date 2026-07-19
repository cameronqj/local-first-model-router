# ADR 0002: Keep the tiny classifier local and advisory

- Status: accepted
- Date: 2026-07-18

## Decision

The default routing signal is a direct configured local embeddings endpoint.
When a versioned artifact is available it uses prefixed query embeddings and a
local k-nearest-neighbor head trained on the development split, with a measured
calibration table. A small prefixed-prototype fallback remains available for
bootstrap and tests. It has no tools, a bounded timeout, and can only support a
local candidate or recommend escalation. It is never submitted to this router
and cannot select itself.

The retained generative adapter uses a direct local OpenAI-compatible chat
endpoint, bounded context/output, strict schema validation, and the same
advisory boundary. It is selected explicitly with `classifier.kind=generative`
and remains experimental.

## Rationale

Routing the router's own classifier would create recursion, hide availability
failures, and make privacy guarantees circular. Advisory output is useful only
after hard policy checks and safe fallback handling.
