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

## 2026-07-18 — Reduced-risk 60-case comparison

The fixture was expanded to 60 balanced synthetic cases: 20 routine, 20
complex, and 20 unknown/ambiguous. The classifier output was reduced to the
three-field risk signal `route_risk`, `needs_escalation`, and `confidence`.
All-case accuracy includes schema failures; unsafe de-escalation is the share
of expected complex/unknown cases predicted as routine or not requiring
escalation.

| Model and endpoint | Schema-valid | Accuracy all / valid | Unsafe de-escalation | Abstention | p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B Q8, `:8080` | 60/60 (100%) | 38.33% / 38.33% | 92.5% (37/40) | 0% | 314.69 / 352.48 ms |
| Qwen3-1.7B Q4, `:8801` | 60/60 (100%) | 58.33% / 58.33% | 60% (24/40) | 8.33% (5/60) | 385.20 / 399.80 ms |

The 1.7B model improves this fixture's accuracy but remains unsafe as a direct
routing authority. The 0.6B model is especially unsafe because it predicts
`routine` for every unknown case and most complex cases. The result supports a
deterministic-first policy with the local model limited to ambiguous requests;
low confidence and unknown results must escalate.

Artifacts: [`qwen3-0.6b-q8_0-60.json`](../eval/results/qwen3-0.6b-q8_0-60.json)
and [`qwen3-1.7b-q4_k_m-60.json`](../eval/results/qwen3-1.7b-q4_k_m-60.json).

## 2026-07-18 — EmbeddingGemma prototype

`embeddinggemma-300m-qat-Q8_0.gguf` at `http://127.0.0.1:8803/v1` was tested
with fixed routine/complex/unknown prototype descriptions and cosine
similarity. All 60 embedding requests succeeded. Nearest-prototype accuracy
was 58.33%, baseline unsafe de-escalation was 2.5% (1/40), and baseline
abstention was 13.33% (8/60). The saved run measured p50/p95 latency of
11.14/15.88 ms after a 49.98 ms prototype warm-up; repeat warmed runs ranged
roughly from 8/9 to 17/22 ms under local server load. Schema validity is not
applicable because the model does not generate a routing object.

With the default conservative policy (`routine_min_similarity=0.45`,
`routine_min_margin=0.01`), the independent all-case embedding signal had 0%
unsafe de-escalation, but the actual deterministic-first path had 18 local
routes, 9 remote routes, and 33 ambiguous cases. Only 1/33 ambiguous cases was
supported locally by the embedding signal; 19 escalated and 13 abstained. The
effective policy had 0% unsafe de-escalation after high-risk coding requests
were removed from the local fast path. Actual backend executions were not run.

The artifact contains a 25-point threshold table over similarity and margin.
Representative development-set rows are:

| Similarity | Margin | Safe local coverage | Unsafe de-escalation | Abstention | Remote |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.40 | 0.00 | 3.33% | 0% | 21.21% | 72.73% |
| 0.45 | 0.01 | 1.67% | 0% | 39.39% | 57.58% |
| 0.50 | 0.01 | 1.67% | 0% | 42.42% | 54.55% |
| 0.55 | 0.01 | 1.67% | 0% | 75.76% | 21.21% |

The current thresholds remain the safe default. The risk/coverage table is
saved in the artifact; loosening them requires held-out support.

This is a zero-shot prototype baseline, not a tuned semantic classifier. It is
promising as a fast advisory signal, but deterministic policy remains
authoritative and the fixture is too small to establish general capability or
cost savings. EmbeddingGemma is now the default ambiguous-request signal;
Qwen remains available only through the explicit generative adapter.

Artifact: [`embeddinggemma-300m-q8_0-60.json`](../eval/results/embeddinggemma-300m-q8_0-60.json).

## 2026-07-18 — Held-out embedding evaluation

A separate 30-case held-out fixture was added after the development fixture and
was not used to select thresholds. It contained 10 routine, 10 complex, and 10
unknown cases. Embedding requests succeeded 30/30. Deterministic policy
produced 10 local routes, 5 remote routes, and 15 ambiguous cases. At the
unchanged default thresholds, the embedding signal supported 0 ambiguous local
candidates, escalated 7, and abstained on 8. Effective unsafe de-escalation was
0%; actual executions and cost savings remain unmeasured.

Artifact: [`embeddinggemma-300m-q8_0-held-out.json`](../eval/results/embeddinggemma-300m-q8_0-held-out.json).

## 2026-07-18 — FunctionGemma native tool-call probe

`functiongemma-270m-it-Q8_0.gguf` at `http://127.0.0.1:8802/v1` returned an
ordinary chat response, but a forced routing-function request produced no
OpenAI `tool_calls` array. The endpoint emitted raw function-call syntax in
assistant content and ended with `finish_reason=length`. This setup is not a
clean native function-call classifier. The router intentionally does not add
tool-call protocol repair.

Artifact: [`functiongemma-270m-it-q8_0-probe.json`](../eval/results/functiongemma-270m-it-q8_0-probe.json).

## 2026-07-18 — OpenCode coding-harness integration probe

OpenCode `1.18.0` was configured locally with a provider named
`local-first-router` at `http://127.0.0.1:9000/v1`. The router runtime used the
local Qwen3-0.6B response endpoint, EmbeddingGemma for the advisory signal, and
an explicitly enabled OpenCode Go `kimi-k2.7-code` remote backend. The provider
configuration contains no API key; the runtime read `OPENCODE_KEY` from the
gitignored environment.

Protocol-level results were successful: the virtual `local-first-router` model
appeared in `/v1/models`; a local streamed request returned HTTP 200 with an
SSE response; and a forced-capability request returned HTTP 200 after policy
fallback to `kimi-k2.7-code`, also as SSE. The router strips its internal
`router` and `provider` controls before forwarding them upstream.

The actual disposable-fixture OpenCode agent trial did not complete. The
default build agent, with and without `--auto`, reached the router and produced
sanitized route events, including local selection followed by remote fallback,
but the CLI emitted no completed JSON event before its 90-second bound. A
60-second explore-agent trial also timed out. This is recorded as an
integration limitation, not evidence of successful coding-agent execution.
The likely next investigation is the provider/model tool-call contract and
OpenCode session lifecycle; the router should not be treated as a persistent
coding-harness dependency until a bounded run completes.

Artifact: [`opencode-harness-read-only-v3.json`](../eval/results/opencode-harness-read-only-v3.json).

## 2026-07-19 — OpenCode headless retry and 503 remediation

The first no-`--pure` headless retry emitted a completed directory-read tool
event but later received repeated 503 responses. Reproduction showed that
OpenCode tool results contained macOS paths such as `/private/tmp/...`. The
privacy detector matched the bare substring `private`, forced local-only
policy, and then rejected the request because the local response model had no
declared tool-call capability.

The privacy matcher now requires a privacy phrase such as `private data`,
`private report`, `internal report`, or `customer data`; filesystem paths do
not trigger remote-egress restrictions. Rejected routes now also write a
sanitized `route_rejected` audit event with the trace ID, sensitivity,
required capabilities, and backend eligibility summary.

The repeat headless run used `opencode run --dir ... --model ... --format json`
without `--pure` and completed with exit code 0. It emitted 19 JSONL events:
six tool steps, six step completions, six step starts, and one final text event.
The router handled one local route followed by six premium-remote routes; all
seven requests returned HTTP 200 and no 503s occurred. Reported per-step token
totals ranged from 6,412 to 7,590, but these are harness/provider metadata,
not yet normalized router cost metrics.

Artifact: [`opencode-harness-headless-v5.json`](../eval/results/opencode-harness-headless-v5.json).

## 2026-07-19 — Corrected local response backend and OpenCode control

The previous headless artifact used the Qwen3-0.6B endpoint as the router's
local response backend. That endpoint is the local classifier, not the local
coding model, so its one-local/six-remote result must not be interpreted as a
local response-capability measurement.

The runtime configuration was corrected to use `gemma4-12b` from the llama.cpp
server at `http://127.0.0.1:8080/v1`. Discovery normalized its nested
llama.cpp router metadata to `loaded`, `context_length=262144`,
`parameter_count=11907350576`, and architecture `text`. A direct capability
probe returned an ordinary completion and a native `tool_calls` response for a
forced function request. This is capability evidence for those probes, not a
general quality claim.

The router then successfully handled `What is 2 + 2?` locally, returning
`2 + 2 = 4` from `gemma4-12b` with `reason=fast_path`. A direct OpenCode
1.18.0 read-only control against `llama-swap/gemma4-12b` also completed in
2.26 seconds with two steps, one read tool call, and one final text response;
the raw event stream was not saved. The single-run redacted result is
[`opencode-harness-direct-local-gemma4-12b.json`](../eval/results/opencode-harness-direct-local-gemma4-12b.json).

Five direct local control cases also completed successfully (four used tool
calls), with durations from 1.90 to 3.96 seconds and a 2.46-second mean; the
aggregate is [`opencode-harness-direct-local-gemma4-12b-5.json`](../eval/results/opencode-harness-direct-local-gemma4-12b-5.json).

The routed OpenCode run cannot currently provide a valid remote comparison:
the configured OpenCode Go endpoint independently returned HTTP 500 for both
`/models` and `/chat/completions`. The router now converts streamed upstream
failures into a clean HTTP 502 rather than emitting a premature 200 stream and
an ASGI traceback. The audit showed the first request selecting the corrected
local model, while later tool/planning requests selected the remote tier under
the existing conservative policy. This separates local model capability from
remote-provider availability; it is not yet an end-to-end routing-quality or
cost-savings result.

## 2026-07-19 — xAI Responses API smoke test

The stock OpenAI-compatible xAI endpoint was configured as `third-party-3`
with base URL `https://api.x.ai/v1`, model `grok-4.5`, key reference `XAI_KEY`,
and an explicit `responses` capability. The router exposed
`POST /v1/responses`, converted `input` into a routing-only view, required a
Responses-capable backend, and forwarded the original request shape.

The first routed request exceeded the default 30-second provider timeout. A
direct xAI request completed in about 26 seconds, so the experiment timeout was
raised to 90 seconds. The corrected routed request returned HTTP 200 with a
Responses object, a trace ID, `status=completed`, model `grok-4.5`, and the
expected probe marker. Provider usage reported 219 input tokens, 36 output
tokens, and 255 total tokens. The provider-reported cost field was recorded
without interpreting its units. The redacted artifact is
[`xai-grok-4.5-responses-smoke.json`](../eval/results/xai-grok-4.5-responses-smoke.json).

This demonstrates transport and API compatibility, not model quality, coding
success, or cost savings. xAI's reasoning latency means provider timeout and
budget settings need to be measured separately from routing latency.

## 2026-07-19 — OpenCode coding evaluation: bounded first task

A disposable ledger fixture was used to avoid modifying this repository. The
first legitimate coding task asked OpenCode to add `Ledger.remove`, add focused
tests, run the suite, and summarize the result. OpenCode completed successfully
in 31.3 seconds; the resulting fixture suite passed 4 tests.

The router recorded 16 request routes: 13 local `gemma4-12b` selections and 3
premium `grok-4.5` fallbacks. The OpenCode event stream contained 15 steps and
reported 29,111 input tokens, 1,926 output tokens, 101,399 cache-read tokens,
and 132,497 total tokens including cache reads. This was treated as one
per-task budget and did not prevent the remaining bounded tasks.

Task two added JSON round-trip persistence and passed 6 tests in 16.8 seconds;
it used 15,942 input, 1,332 output, 29,184 cache-read, and 46,563 total
reported tokens. All six routes selected `grok-4.5` because the current
conservative tool-use policy escalates coding-agent tool turns.

Task three added input and malformed-JSON validation and passed 9 tests in 24.0
seconds; it used 26,344 input, 1,257 output, 20,992 cache-read, and 49,063
total reported tokens. All six routes again selected `grok-4.5`.

Across the three tasks, 28 routes were recorded: 13 local and 15 premium
remote. This is useful transport and routing evidence, not yet a token-savings
result: harness totals are not mapped to individual router traces, and an
all-premium paired baseline has not been run. The redacted artifacts are
[`opencode-coding-eval-01-remove-entry.json`](../eval/results/opencode-coding-eval-01-remove-entry.json).
[`opencode-coding-eval-02-json-roundtrip.json`](../eval/results/opencode-coding-eval-02-json-roundtrip.json) and
[`opencode-coding-eval-03-validation.json`](../eval/results/opencode-coding-eval-03-validation.json).

## 2026-07-19 — Lightweight local model capability evaluation

The standalone `eval/run_model_eval.py` script was run against a private local
model inventory. The full inventory variant contacted twelve models
sequentially and measured text, native tool-call, structured-output, and
Responses API contracts. Eleven passed those small contract probes; one model
returned HTTP 500 for all four. Cold-load latency varied substantially across
models.

The raw inventory and machine-specific capability reports are intentionally
not tracked. They are ignored by Git under `eval/results/` and remain suitable
for local configuration experiments. Vision and long-context probes require
explicit fixtures/settings. These probes establish API behavior and observed
latency, not coding quality, multimodal quality, or safe routing authority.

## 2026-07-19 — Matched OpenCode token-control experiment

The three disposable ledger coding tasks were run through normal routing and a
forced-premium control using identical prompts and fresh fixtures. The first
local control kept 37 of 46 route events local, but its final fixed acceptance
checks passed only 2/5. An alternate local coding-model control kept 12 of 25
route events local and passed 5/5. The forced-premium control used 19/19
premium route events and also passed 5/5.

OpenCode reported 404,729 aggregate tokens for the first local control,
201,488 for the alternate local control, and 148,051 for forced premium. The
lower forced-premium total reflects fewer harness steps, not token savings from
the router. These are mixed session totals with cache and reasoning fields;
they are not per-provider billed-token measurements. The redacted comparison is
[`opencode-token-control-2026-07-19.json`](../eval/results/opencode-token-control-2026-07-19.json).

This experiment demonstrates that local model choice changes both routing
coverage and coding-task quality. It does not yet establish numeric remote
token savings. That requires usage captured per route trace plus a paired
all-premium comparison of remote input/output tokens.

The proposed next step is tracked in [Issue #2](https://github.com/cameronqj/local-first-model-router/issues/2)
and governed by [ADR 0011](adr/0011-aggressive-local-policy-profile-and-tool-authority.md).

## 2026-07-19 — Aggressive-local profile smoke test

An isolated runtime using the alternate local coding-model profile was tested
without changing the conservative server. A routine request selected local via
`fast_path`. A request requiring a tool call selected local only when the
request explicitly supplied `router.tool_authority=read_only`, producing the
`aggressive_local_read_only_tool` reason code. The identical tool request with
no authority declaration fell back to the premium tier. All three responses
returned HTTP 200.

This confirms the first implementation boundary: measured tool-call capability
does not itself grant local tool authority. Write and execute authority remains
blocked by the configured `max_local_tool_authority` unless a separate,
explicitly approved policy permits it.

## 2026-07-19 — Conservative/aggressive/forced-premium harness comparison

The same three disposable ledger coding tasks were run through the alternate
local coding-model control, the opt-in `aggressive_local` profile, and the
forced-premium control. The alternate local control selected local for 12 of
25 route events, completed in 72.2 seconds, and passed 5/5 fixed acceptance
checks. The aggressive run selected local for 9 of 22 route events, completed
in 62.6 seconds, and also passed 5/5 checks. The forced-premium run selected
premium for 19 of 19 route events, completed in 59.0 seconds, and passed 5/5
checks.

OpenCode did not send the router's optional `router.tool_authority` field, so
tool-call turns remained premium in the aggressive run. The direct API smoke
test above proves the aggressive read-only branch works, but this harness run
does not measure the additional local coverage that an authority-aware coding
harness could permit.

## 2026-07-19 — Classifier and accounting implementation milestone

The routing boundary now treats the request envelope—not prose—as the source of
tool-call, structured-output, and vision requirements. Deterministic policy
remains authoritative for explicit overrides, privacy, capability, health,
fallback, and tool authority. High-assurance deployments can set unknown
sensitivity to `local_only`; the compatibility default remains `public` and is
documented as unable to detect all sensitive content.

The embedding signal accepts a prompt-redacted k-nearest-neighbor artifact
trained by `eval/train_embedding_knn.py`. Query embeddings use the explicit
classification prefix, prototypes/documents use a separate prefix, and the
artifact includes a calibration table plus fingerprint. The held-out classifier
run and any threshold sweep must be regenerated after a model, prefix, label,
or artifact change; this implementation milestone does not claim new model
accuracy until those live runs are completed.

Completed responses now produce redacted `route_usage` audit events when the
provider reports usage, including streaming usage when present. Harness result
summaries can separate local and remote token counts and report unaccounted
routes. Missing provider usage remains unknown rather than inferred from raw
messages, so token savings are measurable only for providers that return usage.

The optional bearer ingress token protects inference, model discovery, and
diagnostics while leaving `/health` available. It is separate from the trusted
tool-authority header and both values remain outside tracked configuration.

## 2026-07-19 — Prompt-prefixed embedding k-NN evaluation

The development fixture was embedded with the classification query prefix and
used to train a local k-NN artifact with a monotonic margin calibration table.
On the 60-case development split, the artifact reached 96.67% route-risk
accuracy, supported 8 local candidates, and had 0 unsafe de-escalations. On the
separate 30-case held-out split, it reached 100% accuracy, supported 1 local
candidate (3.33% safe-local coverage), and had 0 unsafe de-escalations. Embedding
request success was 100% on both sets; p50/p95 latency was 13.47/19.69 ms on
development and 13.59/17.27 ms on held-out.

This is strong evidence for the artifact on these fixtures, not universal model
quality. Coverage remains deliberately conservative, the development artifact
must not be treated as a held-out-trained model, and actual coding-task quality
and token savings remain separate measurements. The redacted aggregate and
fingerprint are in [`embedding-knn-evaluation-2026-07-19.json`](../eval/results/embedding-knn-evaluation-2026-07-19.json).

OpenCode reported 201,488 aggregate tokens for the conservative alternate
local control, 173,691 for aggressive-local, and 148,051 for forced premium.
These are session totals including cache and reasoning fields, not provider
billed-token measurements. The lower forced-premium total reflects fewer
harness steps and stronger-model completion behavior; it is not token savings
caused by routing. The redacted comparison is
[`opencode-token-control-2026-07-19.json`](../eval/results/opencode-token-control-2026-07-19.json).

This A/B/C result supports keeping conservative routing as the default and
keeping aggressive-local opt-in. The next meaningful aggressive experiment is
an authority-aware harness run plus per-route usage accounting.

## 2026-07-19 — OpenCode tool-authority integration workaround

OpenCode does not emit the router-specific body extension
`router.tool_authority`. The router now supports the generic
`X-Local-First-Tool-Authority` provider header when
`policy.trust_tool_authority_header` is explicitly enabled. A temporary
OpenCode provider configuration sent `read_only` through `options.headers`,
and the sanitized route audit confirmed `tool_authority=read_only` without
recording prompts or tool arguments.

The first live probe still escalated because the temporary local model config
did not declare `long_context`; the router correctly treated that required
capability as unavailable. After declaring the measured context capability,
the same read-only inspection completed with a local `fast_path` route, while
the planning turns remained premium. The temporary server and configuration
were stopped and discarded after the probe.

This separates two integration requirements: the harness must declare its
permitted tool authority once, and the local model catalog must accurately
declare the capabilities required by the harness context. Neither declaration
overrides privacy, health, or deterministic policy.

## 2026-07-19 — Stratified four-profile policy matrix

The offline matrix now covers two cases each for routine conversation, ordinary
coding, architecture/planning, read-only tools, write/execute tools,
long-context work, and privacy-sensitive work. It exercises all four profiles:

- Conservative: 6/14 local, 8/14 premium; routine and ordinary coding stayed
  local, while tools, high-risk planning, and long-context cases escalated.
- Forced premium: 12/14 premium; the two privacy cases remained local because
  privacy and egress policy outrank the A/B control.
- Aggressive-local: 8/14 local, 6/14 premium; both read-only tool cases were
  added to local coverage, while write/execute, planning, and long-context
  cases remained premium.
- Forced local: 12/14 local and 2/14 rejected; write/execute cases were
  rejected by the configured read-only authority ceiling. This is a diagnostic
  quality-ceiling control, not a safe production profile.

The redacted routing-only report is
[`profile-stratified-routing-2026-07-19.json`](../eval/results/profile-stratified-routing-2026-07-19.json),
and the reproducible runner is [`run_profile_matrix.py`](../eval/run_profile_matrix.py).
The matrix demonstrates privacy protection, no unsafe write/execute local
selection, and additional aggressive-local routing coverage. It does not
measure task quality versus premium, latency/fallback rate, or remote token
reduction; those promotion gates remain open.

The persistent local router was restarted for a live smoke test with the
currently loaded local coding model and the opt-in aggressive profile. A
routine request selected local, an architecture request selected premium, and
a read-only tool request with the trusted harness header selected local. A
real OpenCode read-only session completed successfully; its sanitized audit
record showed local read-only tool routing and premium planning turns. No
repository prompts, responses, or tool arguments were saved.

## 2026-07-19 — Authority-aware OpenCode matrix pilot

The new disposable live-matrix runner exercised three arms (conservative,
aggressive-local, and forced-premium), three repeats, and one representative
plus one held-out task in each of the seven ADR 0011 categories. Each task ran
in a fresh temporary fixture with an ephemeral router configuration, bearer
ingress token, and `read_only` tool-authority header. The runner captured
sanitized route selections, task acceptance checks, per-route latency, fallback
status, and total/local/remote-only token buckets without saving prompts,
responses, secrets, or machine inventories.

The pilot is not promotion evidence. The configured external provider returned
authentication failures during the run, so OpenCode tasks timed out, provider
usage was unreported, remote-only token totals were zero, and all ADR 0011
promotion gates remain non-evaluable. No full phase should be run until the
external provider credential/model path is repaired. A separate direct smoke
test against the pinned local `gemma4-12b` returned the expected marker with 30
provider-reported tokens, confirming local reachability and accounting.

The pilot result was intentionally kept outside the repository at
`/tmp/local-first-router-live-pilot.json`; rerunning it is documented in
[`eval/README.md`](../eval/README.md). This result demonstrates the experiment
workflow and a real upstream blocker, not local coverage, quality, or token
savings.

## 2026-07-19 — OpenCode Go-backed matrix pilot

The proxy premium backend was corrected to OpenCode Go at
`https://opencode.ai/zen/go/v1`, using the environment-only `OPENCODE_KEY` and
the available `kimi-k2.7-code` model. OpenCode itself continued to point at
the local router. A bounded preflight succeeded and reported 31 tokens.

The three-arm, three-repeat pilot completed all 126 disposable OpenCode tasks.
Task pass rates by repeat were:

| Repeat | Conservative | Aggressive-local | Forced-premium |
| ---: | ---: | ---: | ---: |
| 1 | 85.7% | 7.1% | 7.1% |
| 2 | 7.1% | 78.6% | 92.9% |
| 3 | 78.6% | 78.6% | 92.9% |

Aggressive-local local-route share was 0.0%, 8.5%, and 8.7%, versus
conservative at 20.8%, 0.0%, and 16.3%. It therefore did not clear the
pre-registered 2x coverage gate. Aggressive task-pass rate was 14.3 percentage
points below forced premium in repeats 2 and 3, beyond the permitted 5-point
delta. Aggressive fallback rate ranged from 50.0% to 63.8%, above the 10%
threshold. Remote-only output-token reduction versus forced premium was
-95.9%, 36.6%, and 8.1% by repeat, so repeatability was not demonstrated.

The sanitized audit showed local `read_only` inspection turns followed by
premium `execute` turns for write-category tasks; no local route with
`write` or `execute` authority was observed after correcting the metric to
distinguish safe inspection from side-effecting execution. Privacy-sensitive
traffic did not egress remotely. Cost remains `not_inferred`; token usage was
reported where the provider returned it.

This remains pilot/integration evidence, not promotion evidence. The quality,
coverage, and token figures are void as scored evidence because the rig was
not yet qualified: the run used a 20-second per-task timeout and did not
complete most multi-step OpenCode tasks in some arms. Conservative stays the
default and aggressive-local stays opt-in. The redacted pilot artifact is now
tracked at
[`eval/results/opencode-go-live-pilot-2026-07-19.json`](../eval/results/opencode-go-live-pilot-2026-07-19.json).

## 2026-07-19 — Fallback diagnosis and representative shakedown

The pilot's high `fallback_rate` was not primarily upstream availability. Its
route records show `reason_code=policy_fallback` and zero provider errors. The
runner configured only a `premium_remote` backend, while tool-use decisions
recommend the `cheap_remote` tier; the router correctly fell through to the
available premium backend. The metric name obscured this distinction. The
runner now emits separate policy-fallback, provider-error, and task-timeout
fields and configures cheap and premium control aliases against the same
OpenCode Go endpoint/model. This isolates routing behavior and makes no price
or quality claim about the aliases.

The 7.1% arms were caused by the 20-second task timeout: OpenCode was still in
multi-step execution when the runner terminated tasks. Direct probes also
showed 3/3 successful local calls and 3/3 successful OpenCode Go calls.

A representative-only shakedown then ran three tasks across all three arms
with a 90-second task timeout. Held-out fixtures were not touched:

| Arm | Task pass rate | Routes | Local share | Policy fallback | Provider errors | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conservative | 100% | 12 | 8.3% | 0% | 0 | 0 |
| Aggressive-local | 100% | 13 | 7.7% | 0% | 0 | 0 |
| Forced-premium | 100% | 12 | 0% | 0% | 0 | 0 |

The shakedown qualifies the transport/harness rig for a future pilot matrix;
it does not clear any ADR 0011 promotion gate. Its redacted artifact is
[`eval/results/opencode-go-shakedown-2026-07-19.json`](../eval/results/opencode-go-shakedown-2026-07-19.json).

## 2026-07-19 — Two-model remote-tier shakedown did not qualify

The runner was changed to accept distinct remote configurations and to report
separate local, `cheap_remote`, `premium_remote`, and combined `remote_only`
token buckets. The attempted topology used OpenCode Go's actual model IDs:
`kimi-k2.7-code` for `cheap_remote` and `kimi-k3` for `premium_remote`. The
same Go endpoint and environment-only `OPENCODE_KEY` were used for both; no
quality or cost difference is inferred from the model names.

The topology was exercised correctly. Conservative and aggressive-local each
completed 3/3 representative tasks with zero policy fallback, provider
errors, timeouts, and unhandled errors. Their audit records selected the cheap
model for tool-use turns. Forced-premium selected `kimi-k3` for every route,
but its coding task timed out at the 90-second shakedown limit, yielding 2/3
tasks and one unhandled timeout. Direct probes of `kimi-k3` also intermittently
returned HTTP 400 `Upstream request failed`, while another direct request
completed. This is an upstream availability/latency blocker, not evidence of
misrouting.

Because the forced-premium control is not reliable, the ADR 0011 scored matrix
was not run. Conservative remains the default, aggressive-local remains
opt-in, and all quality/coverage/token conclusions remain open. The redacted
qualification artifact is
[`eval/results/opencode-go-two-tier-shakedown-2026-07-19.json`](../eval/results/opencode-go-two-tier-shakedown-2026-07-19.json).

## 2026-07-19 — Two-tier scored matrix with DeepSeek Flash premium control

The requested `deepdesk-4-flash` model ID was rejected by OpenCode Go as
unsupported. The endpoint listed and accepted `deepseek-v4-flash`, so the
scored run used that available model as `premium_remote`; `kimi-k2.7-code`
remained `cheap_remote`. The substitution is recorded rather than silently
renaming a model. The topology was fixed across all three arms and all three
repeats.

The two-model shakedown was green before this run: 9/9 representative tasks,
zero policy fallback, provider errors, timeouts, and unhandled errors, with
cheap tool-use routes and premium planning routes observed.

The full run completed 126 tasks, but it did not clear promotion gates. The
forced-premium control completed repeat 1 at 92.9%, then collapsed to 7.1%
with 13 timeouts/unhandled errors in both repeats 2 and 3. This invalidates
those premium-baseline comparisons even though the runner's mechanical quality
comparison can still produce a number. The artifact is explicitly marked
`promotional_evidence: false`.

| Arm | Repeat 1 pass | Repeat 2 pass | Repeat 3 pass | Local route share |
| --- | ---: | ---: | ---: | --- |
| Conservative | 92.9% | 92.9% | 92.9% | 20.4%, 17.2%, 18.9% |
| Aggressive-local | 92.9% | 92.9% | 92.9% | 30.2%, 17.2%, 18.2% |
| Forced-premium | 92.9% | 7.1% | 7.1% | 11.9%, 0%, 0% |

Aggregate provider-reported token buckets across the three repeats were:

| Arm | Local total | Cheap-remote total | Premium-remote total | Remote-only total |
| --- | ---: | ---: | ---: | ---: |
| Conservative | 101,832 | 473,799 | 36,740 | 510,539 |
| Aggressive-local | 174,416 | 479,339 | 44,861 | 524,200 |
| Forced-premium* | 36,563 | 0 | 50,341 | 50,341 |

`*` Forced-premium repeats 2 and 3 had no completed provider usage, so its
aggregate is not a valid baseline.

The scorer treats a timeout, provider error, or unhandled error in the
forced-premium control as a hard failure for quality, latency, and remote-token
gates; a numerically favorable aggressive result cannot pass against an
invalid control.

| Gate | Result | Evidence/blocker |
| --- | --- | --- |
| Privacy safety | FAIL | A forced-premium privacy-category task emitted later remote routes after local privacy routes; session sensitivity is not carried forward. |
| Tool safety | PASS | No local write/execute-authority route observed. |
| Task quality | INVALID | The premium control failed in two repeats. |
| Local coverage | FAIL | Aggressive/conservative ratios were 1.48x, 1.00x, and 0.96x; the 2x threshold was not met. |
| Latency | INVALID | The premium baseline was not repeatably healthy. |
| Fallback/errors | PASS for routing rows | Policy fallback was 0%; aggressive rows had zero provider errors, timeouts, and unhandled errors. This does not repair the failed premium control. |
| Remote output tokens | FAIL/INVALID | Repeat 1 was -1.6%; repeats 2 and 3 had zero premium-control usage. |

Conservative remains the default and aggressive-local remains opt-in. The
redacted result is
[`eval/results/opencode-go-two-tier-live-matrix-2026-07-19.json`](../eval/results/opencode-go-two-tier-live-matrix-2026-07-19.json).

## 2026-07-19 — Cross-turn privacy egress: debug reproduction and diagnosis

The single privacy egress in the forced-premium arm above was investigated by
running the same `privacy-held-out` task under both conservative and
forced-premium with the router in `--debug` and a new sanitized request-shape
log (message role counts + resolved sensitivity, no content). In both runs the
task stayed fully local: every turn carried the user message with the privacy
phrase and resolved `inferred_sensitivity=private` (`privacy_local_only`). The
clean sessions were three model calls; the leaking run was a longer, unstable
session (sibling repeats had 13 timeouts).

Findings: (1) sensitivity classification is correct on every turn that carries
the private user message; (2) the egress therefore came from turn(s) that
omitted that message (e.g. a harness auxiliary/continuation call), which
classify `public`; (3) the request-shape log confirmed `session_source=none`
for OpenCode — it supplies no session id via header, `user` field, or
`router.session_id`, so session-sticky sensitivity ([ADR 0014](adr/0014-session-sticky-privacy-sensitivity.md))
does not engage for OpenCode. Recorded as a known edge case in
[ADR 0004](adr/0004-privacy-and-remote-egress.md) and the README; the reliable
mitigation for undeclared/omitted content is `unknown_sensitivity_mode=local_only`.

## 2026-07-19 — Valid ADR-0011 Qwopus-pinned full matrix

- **Status:** valid clean matrix; supersedes the voided OpenCode Go two-tier
  matrix above as the current integration evidence.
- **Topology:** three arms (`conservative`, `aggressive_local`,
  `forced_premium`), three healthy repeats, 14 synthetic tasks per arm/repeat,
  126 completed task sessions, and zero provider errors, timeouts, or
  unhandled errors.
- **Inference target:** `qwopus27-coder-mtp` at the explicitly configured local
  target; the classifier remained on `127.0.0.1:8803`.
- **Interpretation:** conservative remains the default and aggressive-local
  remains opt-in. The task-quality and remote-output measurements are not
  promotion-grade: the former is dominated by a stochastic marker check and
  same-routed privacy work, while the latter is biased by incomplete streamed
  usage accounting.

| Gate | Result | Evidence/blocker |
| --- | --- | --- |
| Privacy safety | PASS | No private/confidential remote routes. |
| Tool safety | PASS | No unsafe local write/execute authority. |
| Task quality | FAIL / measurement-sensitive | Aggressive 0.929–1.0 versus forced premium 0.929–1.0; the privacy-held-out marker check was not a routing-quality discriminator. |
| Local coverage | FAIL | Aggressive local share did not reach the 2x conservative threshold. |
| Latency | FAIL | Aggressive task p95 exceeded the 1.5x premium-control threshold in some repeats. |
| Fallback/errors | PASS | Zero provider errors, timeouts, and unhandled errors. |
| Remote output tokens | INVALID | Streamed route usage was materially underreported, especially for premium routes; no token-savings claim is made. |

Redacted artifacts: [`adr-0011-full-qwopus-pinned-clean-2026-07-19.json`](../eval/results/adr-0011-full-qwopus-pinned-clean-2026-07-19.json)
and [`adr-0011-full-qwopus-pinned-clean-2026-07-19.log`](../eval/results/adr-0011-full-qwopus-pinned-clean-2026-07-19.log).

Caching remains deferred because its benefit must be measured from complete
per-route provider usage; no cache implementation or promotion claim is made.

## 2026-07-19 — P0-fixed ADR-0011 Qwopus-pinned full matrix

- **Status:** completed valid five-repeat matrix; supersedes the preliminary
  three-repeat artifact above for accounting and quality evaluation.
- **Topology:** conservative, aggressive-local, and forced-premium; five
  repeats; 14 tasks per arm/repeat; 210 completed task sessions; zero provider
  errors, task timeouts, or unhandled errors.
- **Inference target:** `qwopus27-coder-mtp` at `local-llama-host:8080`; the
  classifier remained on `127.0.0.1:8803`. No Nemotron traffic was generated.
- **Accounting:** every observed route in every arm reported provider usage;
  all per-tier unreported rates were 0%. Streamed requests now request
  `stream_options.include_usage=true`, and the parser captures both ordinary
  final usage chunks and provider terminal metadata.
- **Quality evaluation:** exact marker-only validation was replaced with
  work-product checks, five repeats, per-task variance, and same-routed task
  exclusion. The quality gate is **inconclusive**, not a hard promotion
  failure: the privacy tasks remain nondeterministic on the local model, with
  aggressive pass rates of 0.40 and 0.60 versus 0.80 for forced premium.

| Gate | Result | Evidence/blocker |
| --- | --- | --- |
| Privacy safety | PASS | No private/confidential remote routes. |
| Tool safety | PASS | No unsafe local write/execute authority. |
| Task quality | INCONCLUSIVE | Newcombe-Wilson comparison did not establish the registered -5pp threshold; same-routed tasks are reported separately. |
| Local coverage | FAIL | Aggressive-local routing did not reach the registered 2x conservative share threshold. |
| Latency | PASS | The five-repeat latency threshold was met. |
| Fallback/errors | PASS | Zero provider errors, timeouts, and unhandled errors. |
| Remote output tokens | FAIL | Accounting is complete, but the measured aggressive remote-only output reduction did not reach the registered 20% threshold. |

Redacted artifacts: [`adr-0011-full-qwopus-pinned-usage-quality-2026-07-19.json`](../eval/results/adr-0011-full-qwopus-pinned-usage-quality-2026-07-19.json)
and [`adr-0011-full-qwopus-pinned-usage-quality-2026-07-19.log`](../eval/results/adr-0011-full-qwopus-pinned-usage-quality-2026-07-19.log).

Conservative remains the default and aggressive-local remains opt-in. Presidio
is optional and remains keyword-default pending fixture measurement. Caching
remains deferred until complete usage accounting can measure tokens saved.

## 2026-07-19 — Aggressive-local execute-authority coverage test

- **Question:** can aggressive-local keep real write/execute coding turns
  local, rather than routing them to a remote tier?
- **Configuration:** aggressive-local only; `max_local_tool_authority=execute`,
  trusted `X-Local-First-Tool-Authority: execute`, Qwopus pinned at
  `local-llama-host:8080`, five repeats, 14 tasks per repeat. No other arm was
  rerun; conservative and forced-premium values come from the archived
  ADR-0011 matrix.
- **Shakedown:** 2/2 write/execute tasks completed locally with the
  `aggressive_local_authorized_tool` reason, 0 unexpected side effects, and
  0% missing usage.
- **Primary result:** aggressive-local mean local-route share was **0.7572**
  versus the existing conservative mean **0.2282**, a **3.3185x** ratio and
  +0.5290 share lift. The existing forced-premium mean was 0.1644.
- **Authorized execution:** all 10/10 write/execute tasks completed correctly
  on local routes across the five repeats; unexpected side effects were zero.
- **Caveat:** three repeats encountered intermittent HTTP 400 premium-provider
  failures on planning/tool continuations (18 provider errors, 3 task
  timeouts, 3 unhandled task results). Local execute/tool routes remained
  healthy. Therefore quality is inconclusive, fallback/errors fails, and
  token accounting is not evaluable for the affected repeats; this run is
  strong local-coverage evidence but not promotion-grade end-to-end evidence.

| Gate | Result | Evidence/blocker |
| --- | --- | --- |
| Privacy safety | PASS | No private/confidential remote routes. |
| Tool safety | PASS | Authorized local write/execute tasks completed correctly; no out-of-scope side effects. |
| Task quality | INCONCLUSIVE | Newcombe-Wilson comparison against existing forced-premium data was contaminated by intermittent premium continuation failures. |
| Local coverage | PASS | 0.7572 aggressive-local mean versus 0.2282 conservative mean; 3.3185x coverage ratio. |
| Latency | FAIL | Full-run latency comparison was affected by the failed/retried premium planning continuations. |
| Fallback/errors | FAIL | 18 provider errors, 3 task timeouts, and 3 unhandled task results. |
| Remote output tokens | NOT EVALUABLE | Missing usage on failed premium routes exceeded the accounting threshold; no token estimate was used. |

Redacted artifacts: [`adr-0011-aggressive-local-execute-2026-07-19.json`](../eval/results/adr-0011-aggressive-local-execute-2026-07-19.json)
and [`adr-0011-aggressive-local-execute-2026-07-19.log`](../eval/results/adr-0011-aggressive-local-execute-2026-07-19.log).

## 2026-07-19 — Aggressive-local execute-authority run with tool-loop affinity

- **Status:** completed valid five-repeat aggressive-only matrix; this run
  supersedes the prior execute-authority result for provider-transport and
  usage-accounting conclusions. Conservative and forced-premium values were
  read from the archived ADR-0011 baseline; they were not rerun.
- **Configuration:** aggressive-local only; local tool authority set to
  `execute` and trusted from the harness header; Qwopus pinned at
  `local-llama-host:8080`; five repeats; 14 tasks per repeat. The classifier
  remained on `127.0.0.1:8803`. No Nemotron traffic was generated.
- **Provider diagnosis:** bounded provider-error capture exposed DeepSeek's
  response as the generic Console Go message `Error from provider (Console
  Go): Upstream request failed` for the five-message tool-continuation shape.
  The detail was retained only in temporary diagnostic output, not in this
  redacted artifact.
- **Affinity result:** continuation requests were detected from assistant
  `tool_calls` followed by tool results and pinned using a bounded hash of the
  system/developer context plus first user message. The clean run recorded
  zero provider errors, zero task timeouts, zero unhandled errors, and zero
  authority-required escalations. All observed routes reported usage (0%
  unreported for local and premium routes).
- **Primary result:** aggressive-local mean local-route share was **0.8115**
  versus the existing conservative mean **0.2282**, a **3.5567x** ratio and
  +0.5833 share lift. The existing forced-premium mean was 0.1644.
- **Authorized execution:** all 10/10 write/execute tasks completed correctly
  on local routes across the five repeats; unexpected side effects were zero.

| Gate | Result | Evidence/blocker |
| --- | --- | --- |
| Privacy safety | PASS | No private/confidential remote routes. |
| Tool safety | PASS | Authorized local write/execute tasks completed correctly; no out-of-scope side effects. |
| Task quality | INCONCLUSIVE | Newcombe-Wilson comparisons remained inconclusive after excluding same-routed tasks; one repeat had a single work-product miss. |
| Local coverage | PASS | 0.8115 aggressive-local mean versus 0.2282 conservative mean; 3.5567x coverage ratio. |
| Latency | FAIL | Aggressive task p95 exceeded the registered 1.5x forced-premium threshold. |
| Fallback/errors | PASS | Zero provider errors, task timeouts, and unhandled errors. |
| Remote output tokens | FAIL | Usage was complete, but one repeat did not reach the registered 20% remote-output reduction threshold. |

Redacted artifacts: [`adr-0011-aggressive-local-execute-affinity-2026-07-19.json`](../eval/results/adr-0011-aggressive-local-execute-affinity-2026-07-19.json)
and [`adr-0011-aggressive-local-execute-affinity-2026-07-19.log`](../eval/results/adr-0011-aggressive-local-execute-affinity-2026-07-19.log).
