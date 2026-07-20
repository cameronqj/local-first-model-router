# ADR 0016: Best-effort provider affinity for tool loops

- **Status:** Accepted
- **Date:** 2026-07-19
- **Decision owners:** Router maintainers

## Context

OpenCode does not provide a session identifier to the router. A tool loop can
therefore be observed only from its message history: an assistant message with
`tool_calls` followed by one or more `tool` results. Stateless per-turn
classification can otherwise switch a loop from local to remote (or between
remote providers). A provider may reject a continuation containing a tool call
lineage produced by another model.

## Decision

When a request advertises tool capability, the router hashes a stable
conversation prefix consisting of system/developer instructions and the first
user turn. The bounded in-memory `ToolLoopAffinityStore` records the selected
backend tier for that prefix. A later request whose history contains an
assistant tool call followed by a tool result is pinned to the recorded tier
and bypasses per-turn tier reclassification. The pinned tier has no policy
fallback: if it is unavailable or disallowed, the continuation fails safely
rather than being handed to another provider.

The key is a content hash only; raw messages are not stored or logged. The
store is bounded with LRU eviction. If context compaction changes the system
or first-user prefix, the hash changes and affinity can break. This is
best-effort loop continuity, not a durable session guarantee.

## Boundary

This decision provides routing affinity only. It does not repair, normalize,
or reinterpret tool-call protocol shapes, preserving ADR 0001's boundary that
tool-call repair belongs to `local-tool-proxy`.

## Consequences

- A tool loop that starts on local stays local across its continuations; a
  loop that starts on a remote tier stays with that tier/provider.
- Provider availability loss can fail a loop instead of silently splitting it
  across providers.
- Memory is bounded and the key contains no raw conversation content.
- Affinity is process-local and expires through bounded LRU eviction or process
  restart.

## Validation

Hermetic tests cover bounded eviction and continuation pinning for
conservative, aggressive-local, and forced-premium profiles. Live evaluation
reports the affinity reason and continuation shape in sanitized diagnostics.
