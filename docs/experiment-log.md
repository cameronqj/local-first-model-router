# Experiment log

## 2026-07-18 — Initial routing MVP

- **Status:** implementation baseline; no live-provider result is claimed.
- **Tracked by:** [Issue #1](https://github.com/cameronqj/local-first-model-router/issues/1).
- **Demonstrated:** deterministic local-first routine routing, safe escalation
  categories, privacy/egress enforcement, explicit model overrides, model
  inventory normalization, status handling, sanitized traces, and offline API
  pass-through.
- **Not measured yet:** classifier recall/precision, task success by category,
  end-to-end latency impact, provider cost, and capability reliability on real
  model versions.
- **Open question:** compare the local Qwen3 0.6B Q8_0 routing model with a
  Qwen3 1.7B Q4 variant using frozen routing fixtures and real endpoint timings.

No raw prompts, credentials, provider responses, or private paths belong in this
file. Add reproducible aggregate results here after a live experiment.
