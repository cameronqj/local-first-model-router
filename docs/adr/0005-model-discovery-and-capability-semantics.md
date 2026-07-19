# ADR 0005: Separate discovery, capability, and availability

- Status: accepted
- Date: 2026-07-18

## Decision

Normalize standard `/v1/models` and llama.cpp router `/models` inventories into
descriptive `ModelRecord` objects. Lifecycle statuses are preserved. A required
capability is eligible only when its declared or measured field is explicitly
true; unknown is not true. Capability probes are separate from discovery.

## Consequences

Model IDs, architecture, parameter count, and context length help operators
understand an inventory but never establish intelligence or task success.
