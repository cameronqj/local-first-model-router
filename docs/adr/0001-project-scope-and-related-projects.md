# ADR 0001: Scope and relationship to related projects

- Status: accepted
- Date: 2026-07-18

## Context

Adjacent tools may own structured responses, delivery control, or tool-call
protocol repair. A router could accidentally absorb all three concerns.

## Decision

This repository owns model discovery, policy-driven backend selection, an
OpenAI-compatible request surface, and routing measurement. It does not execute
tools, own an agent loop, or repair tool-call protocol shapes. Integrations with
agent, harness, and protocol-repair projects remain outside this runtime.

## Consequences

The router remains composable and testable offline. Capability metadata may
describe tool-call support, but protocol repair and tool execution remain outside
this boundary.
