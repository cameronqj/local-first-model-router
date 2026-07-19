# ADR 0006: Keep measured performance separate from metadata

- Status: accepted
- Date: 2026-07-18

## Decision

Latency, time-to-first-token, throughput, estimated cost, capability probe
results, and task success rates are recorded as measured/evaluated fields. They
are not inferred from model names, parameter counts, or provider declarations.

## Consequences

The catalog can report useful measurements without pretending that transport
speed is model quality or that a declared capability is reliable in practice.
