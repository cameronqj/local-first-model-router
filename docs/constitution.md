# Project Constitution

## Purpose

`local-first-model-router` is a focused experimental router for making local
inference the default when it is safe and observable, while keeping escalation
to stronger configured backends explicit.

## Principles

1. **Policy before prediction.** The classifier is advisory. Explicit overrides,
   privacy, capability requirements, health, and configured fallback rules have
   final authority.
2. **Prefer safe escalation.** False escalation is acceptable; confident
   de-escalation to an incapable model is not.
3. **Local by default.** Remote egress is disabled unless explicitly enabled,
   and private/confidential data stays local unless a caller deliberately opts
   into a policy that permits it.
4. **Contracts before convenience.** Classifier output and backend metadata cross
   explicit schemas before they influence a route.
5. **Descriptive metadata is not intelligence.** Model names and inventories do
   not establish quality or capability. Probes and evaluations are separate.
6. **Auditable without oversharing.** Default traces contain route metadata only;
   raw prompts, secrets, and full message bodies are excluded.
7. **Small boundaries.** This project routes and measures. It does not execute
   tools, own an agent loop, or repair tool-call protocol shapes.
8. **Evidence over adjectives.** README claims must be supported by tests or a
   clearly labeled experiment and must distinguish demonstrated behavior from
   live-provider hypotheses.

## Evidence levels

- **Demonstrated:** deterministic tests in this repository.
- **Integration candidate:** implemented behind an injected HTTP-compatible
  adapter, but not verified against every provider.
- **Unproven:** universal quality ranking, production security, and end-to-end
  task success improvements.

Meaningful precedence or boundary changes require an ADR and a focused offline
test. There is intentionally no `tasks/` directory; the initial build is tracked
in [GitHub Issue #1](https://github.com/cameronqj/local-first-model-router/issues/1).
