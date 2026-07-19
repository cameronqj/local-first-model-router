# ADR 0001: Scope and relationship to related projects

- Status: accepted
- Date: 2026-07-18

## Context

The sibling projects cover structured agent responses, repo-native delivery
control, and local-model tool-call repair. A router could accidentally absorb
all three concerns.

## Decision

This repository owns model discovery, policy-driven backend selection, an
OpenAI-compatible request surface, and routing measurement. It does not execute
tools, own an agent loop, repair tool-call protocol shapes, or replace
`structured-output-agent`, `agent-cockpit`, `local-tool-proxy`, or Projects 1,
3, 7, and 11. Those project numbers are portfolio references, not runtime
dependencies.

## Consequences

The router remains composable and testable offline. Capability metadata may
describe tool-call support, but protocol repair and tool execution remain outside
this boundary.
