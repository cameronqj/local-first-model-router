# ADR 0014: Session-sticky privacy sensitivity

- **Status:** accepted
- **Date:** 2026-07-19

## Decision

Once a request in a session is classified `private` or `confidential`
(explicitly declared or inferred from that request's own text), the router
pins every subsequent request that carries the same session id to at least
that sensitivity for as long as the session is held in the store, regardless
of what a later request's own text contains. Sensitivity is monotonic within
a session: it can only be elevated by a later turn, never downgraded by one.

The session id is sourced once per request, in priority order:

1. an `X-Local-First-Session` request header;
2. the OpenAI-compatible top-level `user` field in the request body;
3. `router.session_id` in the request body.

If none is present, there is no session to pin, and the request is governed
only by `policy.unknown_sensitivity_mode` (ADR 0004).

`RouterService` keeps a small in-memory `SessionSensitivityStore` mapping
session id to the highest sensitivity observed, bounded to a fixed number of
sessions (default 4096) with least-recently-touched eviction once the bound
is exceeded. The store holds only a session identifier and a
`public`/`private`/`confidential` value; it never stores message content,
and session ids are not written into the route audit.

The elevation happens once, in `RouterService._route`, before
`Router.route()` is called: the effective sensitivity is
`max(this request's inferred/explicit sensitivity, sticky-remembered value
for the session)`, and that resolved value is always passed through as
`explicit_sensitivity`, so `apply_sensitivity_policy` in `routing.py` cannot
independently re-derive a lower value from the current request's text alone.

## Rationale

`infer_sensitivity()` classifies each request from only that request's own
message text, in isolation from the rest of the conversation. A live
multi-turn OpenCode evaluation showed this is unsound across a session:
turns 1-4 of one session stated a privacy phrase and correctly routed local
with reason `privacy_local_only`, but the harness's condensed context did not
resend that phrase on turns 5-8, which were then classified `public` and
egressed to a remote provider (`forced_premium_control`) before turn 9
returned to local. The router is intentionally stateless per request and has
no visibility into the harness's context window, so no amount of better
keyword matching on a single request's text can hold a privacy guarantee
once *any* turn in the session has established that the conversation is
sensitive.

Session-sticky sensitivity is a bounded, content-free complement to
per-request inference, not a replacement for it, and not a full fix for
under-detection. It still depends on some turn in the session having been
classified `private`/`confidential`, whether by keyword match or by an
explicit `router.sensitivity` field; a session that never surfaces a privacy
marker on any turn gets no stickiness from this mechanism. Operators who
cannot tolerate that residual gap should set `policy.unknown_sensitivity_mode`
to `local_only` (ADR 0004), which pins keyword-less traffic local by default
rather than relying on detection at all. See ADR 0004's note on the
`unknown_sensitivity_mode` coverage/cost trade-off, restated in the README.

This is a precedence-affecting change, so it is recorded here per the
constitution's requirement for an ADR and a focused offline test on any
precedence or privacy change. It preserves the constitution's fail-closed
spirit: elevation only ever moves a request toward `local`, never toward
remote egress, and the store's bound and content-free contents keep it
consistent with "auditable without oversharing."

## Consequences

- A session that ever sends a privacy-marked turn stays local for the rest
  of its lifetime in the store, even under `forced_premium` or
  `aggressive_local` profiles, closing the specific multi-turn egress this
  ADR responds to.
- Long-running deployments with many distinct sessions bound memory growth
  via the store's fixed size; under sustained load beyond the bound, the
  oldest untouched sessions lose their stickiness and fall back to
  per-request inference plus `unknown_sensitivity_mode`.
- Session ids are caller-supplied (header, `user`, or `router.session_id`)
  and are not verified identities; a caller that reuses or fabricates ids
  can affect only its own routing behavior, not another tenant's, since the
  store only ever elevates toward `local`.
