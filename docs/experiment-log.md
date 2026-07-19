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

## 2026-07-18 — Qwen3 1.7B Q4 classifier comparison

- **Endpoint/model:** `http://127.0.0.1:8801/v1`, `Qwen3-1.7B-Q4_K_M.gguf`.
- **Same 12-case fixture, 256-token budget:** 11/12 schema-valid (`0.9167`),
  4/11 valid intent matches (`0.3636`), mean latency 988.74 ms, maximum
  latency 1581.20 ms.
- **512-token follow-up:** still 11/12 schema-valid and 4/11 valid intent
  matches (`0.3636`), mean latency 963.97 ms. More output budget did not improve
  this fixture.
- **Comparison:** Qwen3 0.6B Q8_0 scored 12/12 schema-valid and 5/12 intent
  matches (`0.4167`) at 911.39 ms mean latency. On this narrow fixture, the
  1.7B Q4 model does not justify replacing the current classifier based on
  routing accuracy.
- **Artifacts:** [`eval/results/qwen3-1.7b-q4_k_m.json`](../eval/results/qwen3-1.7b-q4_k_m.json)
  and [`eval/results/qwen3-1.7b-q4_k_m-512.json`](../eval/results/qwen3-1.7b-q4_k_m-512.json).

This is a small synthetic classifier fixture, not a model-quality leaderboard.
