# ADR 0004: Remote egress is explicit and privacy constrained

- Status: accepted
- Date: 2026-07-18

## Decision

Remote backends are disabled by default. Public traffic may use them only when
remote egress is explicitly enabled. Private and confidential traffic remains
local unless an explicit policy allows it; otherwise no remote candidate is
eligible. Debug logging is opt-in and warned as sensitive.

## Rationale

The classifier is not a privacy scanner or consent mechanism. Policy must be
deterministic and fail closed for sensitive traffic.
