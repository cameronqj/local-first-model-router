# ADR 0004: Remote egress is explicit and privacy constrained

- Status: accepted
- Date: 2026-07-18

## Decision

Remote backends are disabled by default. Public traffic may use them only when
remote egress is explicitly enabled. Private and confidential traffic remains
local unless an explicit policy allows it; otherwise no remote candidate is
eligible. Debug logging is opt-in and warned as sensitive.

## Rationale

The classifier is not a privacy scanner or consent mechanism. The default
unknown-sensitivity mode preserves compatibility and treats undeclared content
as public, so callers must provide explicit sensitivity for high-assurance use.
Set `policy.unknown_sensitivity_mode` to `local_only` to make unclassified
traffic local-only. This is conservative for egress but does not detect every
kind of sensitive content; a future PII detector would remain a separate
policy signal.
