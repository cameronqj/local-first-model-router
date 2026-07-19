# ADR 0008: Sanitize route audit records

- Status: accepted
- Date: 2026-07-18

## Decision

Every successful route records a trace ID, intent, complexity, confidence,
selected tier/model, reason code, and fallback flag. Default records omit raw
prompts, secrets, full messages, tool schemas, and provider responses. Debug mode
does not change the default and must be treated as sensitive by the caller.

## Rationale

Routing behavior needs to be diagnosable without creating a second data-exfiltration
path through logs.
