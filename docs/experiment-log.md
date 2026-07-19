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

## 2026-07-18 — Provider-neutral live smoke test

- **Local endpoint:** health and model inventory returned HTTP 200.
- **External inventory:** an authenticated OpenAI-compatible `/v1/models`
  request returned 22 model IDs.
- **Generic config path:** a `third-party-2` premium backend referenced an
  environment key and selected `kimi-k2.7-code` for a planning request.
- **Observed result:** HTTP 200, response ID present, `finish_reason=stop`, and
  a substantive JSON planning response with a 1024-token completion budget.
- **Boundary finding:** an 8-token probe returned only reasoning text, and a
  256-token planning request returned empty assistant content. The backend now
  classifies empty non-tool assistant content as a provider error rather than a
  successful empty answer. This is a provider/budget behavior, not evidence of
  routing quality.

## 2026-07-18 — Local classifier fixture evaluation

- **Fixture:** 12 synthetic routing cases covering routine, coding, structured
  extraction, tool use, planning, and architecture.
- **Model:** `Qwen/Qwen3-0.6B-GGUF:Q8_0` via the local endpoint.
- **Result:** 12/12 schema-valid (`1.0`), but only 5/12 expected intent matches
  (`0.4167` accuracy over valid outputs); mean latency was 911.39 ms and max
  latency was 1003.38 ms.
- **Interpretation:** the model can produce the schema after the stricter
  classifier prompt, but its intent boundary is not reliable enough to be an
  authority. Deterministic fast paths and conservative policy remain necessary.
- **Artifact:** [`eval/results/qwen3-0.6b-q8_0.json`](../eval/results/qwen3-0.6b-q8_0.json).
