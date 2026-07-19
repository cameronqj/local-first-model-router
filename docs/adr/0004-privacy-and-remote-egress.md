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

## Known limitation: cross-turn sensitivity

Sensitivity is inferred per request from that request's own message text. In a
normal multi-turn session the harness re-sends the message carrying the privacy
phrase, so every turn is classified private and stays local. A turn that omits
that message (e.g. certain harness auxiliary/continuation calls) can be
classified `public` and, under a remote-enabled policy, egress. This was
observed once in a live forced-premium (test-only) matrix run and could not be
reproduced in a clean session; the classifier held private on every turn that
carried the user message. Session-sticky sensitivity ([ADR 0014](0014-session-sticky-privacy-sensitivity.md))
addresses it only when the harness supplies a stable session id — OpenCode was
measured to send none. The reliable mitigations are `unknown_sensitivity_mode=local_only`
and explicit per-request sensitivity. Treated as a known edge case, not a
blocking defect, consistent with the project's experimental status.
