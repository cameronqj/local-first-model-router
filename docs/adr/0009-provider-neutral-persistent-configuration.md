# ADR 0009: Use provider-neutral persistent runtime configuration

- Status: accepted
- Date: 2026-07-18

## Context

The router is intended to sit persistently in front of coding harnesses. A CLI
flag for one named provider would make the runtime provider-specific, make
multiple backends awkward, and encourage secrets to be embedded in commands or
checked-in files.

## Decision

Use a secret-free JSON config with named backend entries. Each entry declares a
tier, OpenAI-compatible base URL, optional model pin, and an `api_key_env`
reference. Indexed environment variables such as
`THIRD_PARTY_INFERENCE_KEY_1` and `_2` are supported when no config file is
provided. `serve` builds one persistent service, discovers configured model
inventories at startup, and keeps authenticated clients for the process
lifetime.

## Consequences

Adding a provider does not require provider-specific code or CLI flags. Secrets
remain outside committed config and audit records. Startup discovery is bounded
by endpoint timeouts; an unavailable provider remains unavailable rather than
being silently treated as capable.
