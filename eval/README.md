# Classifier evaluation

This evaluation measures the tiny local routing classifier as a risk detector.
It is intentionally separate from model metadata and end-to-end task quality.

The fixture prompts are synthetic and public. The runner saves only case IDs,
expected/predicted labels, schema validity, confidence, latency, and failure
categories. It does not save prompts, secrets, full model responses, or hidden
reasoning.

Run it against a preferred local OpenAI-compatible model:

```bash
python3 eval/run_classifier_eval.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model 'Qwen/Qwen3-0.6B-GGUF:Q8_0' \
  --max-tokens 256 \
  --output eval/results/my-model.json
```

The result reports schema-valid rate, accuracy over all cases, accuracy over
valid cases, unsafe-de-escalation rate, abstention rate, and p50/p95 latency.
Compare `schema_valid_rate` before interpreting accuracy. A model that does not
produce schema-valid classifications is not ready to be trusted as the primary
classifier. Results are evidence for this fixture only, not a universal
model-quality ranking.

This generative evaluation is retained for experimental Qwen-style adapters;
it is not the default routing path.

## Embedding prototype experiment

An embedding model can be evaluated without asking it to generate JSON. The
prototype runner embeds three short, fixed descriptions for `routine`,
`complex`, and `unknown`, then assigns each fixture case to the nearest
prototype by cosine similarity:

```bash
python3 eval/run_embedding_eval.py \
  --base-url http://127.0.0.1:8803/v1 \
  --model 'embeddinggemma-300m-qat-Q8_0.gguf' \
  --output eval/results/my-embedding-model.json
```

For this experiment, schema validation is `not_applicable`; the report instead
contains embedding request success rate, nearest-prototype accuracy, the
thresholded policy operating point, threshold risk/coverage table, unsafe
de-escalation, safe local traffic, remote escalation, abstention, and latency.
The default operating point is a minimum routine similarity of `0.45` and a
top-vs-runner-up margin of `0.01`:

```bash
python3 eval/run_embedding_eval.py \
  --base-url http://127.0.0.1:8803/v1 \
  --model 'embeddinggemma-300m-qat-Q8_0.gguf' \
  --routine-min-similarity 0.45 \
  --routine-min-margin 0.01 \
  --output eval/results/my-embedding-model.json
```

This is a zero-shot prototype baseline, not a tuned semantic router or
evidence of universal embedding quality. The report separates prototype
warm-up latency from per-request p50/p95 latency. Estimated cost savings are
not measured by this repository. It also separates deterministic routes from
embedding-supported candidates and records actual executions as `null` for
classification-only runs.

The 60-case fixture is the development set. Repeat the same command with
`--cases eval/classifier_cases_held_out.json` and a separate output path for
held-out evidence. Thresholds must be selected using development data only.

## Lightweight local model evaluation

Run a small capability and latency profile against any OpenAI-compatible model
server. By default, only models reported as `loaded` or `sleeping` by
`/v1/models` are tested:

```bash
python3 eval/run_model_eval.py \
  --base-url http://localhost:8080/v1 \
  --model MODEL_ID \
  --probe-responses \
  --output /tmp/gemma4-eval.json \
  --config-output /tmp/gemma4-config-fragment.json
```

The probes test ordinary text, native tool calls, structured JSON output, and
optionally Responses, vision, and a bounded long-context request. The output
contains measured capabilities, latency, usage, model discovery status, and a
mergeable `local` configuration fragment. It never saves prompts or responses.
An image fixture is required for the vision probe:

```bash
python3 eval/run_model_eval.py \
  --base-url http://server/v1 \
  --model vision-model \
  --image fixtures/example.png
```

This script measures transport and capability contracts; it does not rank
model intelligence or infer vision support from model names or metadata alone.
Using `--include-unloaded` may load models, evict the currently active model,
and expose cold-start latency. Use it as an offline inventory experiment, not
as a production health check.

## Routing profile matrix

Run the small offline policy matrix to compare conservative, forced-premium,
aggressive-local, and forced-local diagnostic behavior across routine
conversation, ordinary coding, architecture/planning, read-only tools,
write/execute tools, long-context work, and privacy-sensitive work:

```bash
python3 eval/run_profile_matrix.py \
  --output eval/results/profile-stratified-routing-2026-07-19.json
```

The report contains route selections and predeclared promotion-gate status,
but does not execute model tasks or claim quality, latency, token, or cost
improvements. Those gates require a separate matched harness evaluation.

Before a live matrix, run the representative-only harness shakedown. It uses
three disposable tasks across conservative, aggressive-local, and
forced-premium, and never touches held-out fixtures:

Set these for your own environment first; the repository intentionally does
not assume a particular LAN address:

```bash
export LOCAL_BASE_URL=http://localhost:8080/v1
export CLASSIFIER_BASE_URL=http://127.0.0.1:8803/v1
export LOCAL_MODEL=your-local-model-id
```

```bash
python3 eval/run_aggressive_live_matrix.py \
  --phase shakedown \
  --local-base-url "$LOCAL_BASE_URL" \
  --classifier-base-url "$CLASSIFIER_BASE_URL" \
  --local-model "$LOCAL_MODEL" \
  --remote-base-url https://opencode.ai/zen/go/v1 \
  --remote-model deepseek-v4-flash \
  --remote-name opencode-go-premium \
  --remote-api-key-env OPENCODE_KEY \
  --cheap-base-url https://opencode.ai/zen/go/v1 \
  --cheap-model kimi-k2.7-code \
  --cheap-name opencode-go-cheap \
  --cheap-key-env OPENCODE_KEY \
  --task-timeout 90 \
  --output /tmp/router-shakedown.json
```

The shakedown must have zero provider errors, zero task timeouts, and zero
unhandled errors before a scored pilot is attempted. `policy_fallback_rate`
is reported separately from provider errors: a policy fallback means the
preferred tier was unavailable and another configured tier was selected; it
does not by itself prove an upstream outage.

The scored matrix uses one fixed topology: local, `kimi-k2.7-code` as the
cheap control, and `deepseek-v4-flash` as the premium control. The requested
`deepdesk-4-flash` identifier is not supported by the configured endpoint;
`deepseek-v4-flash` is the available model used in the recorded experiment.
These model names do not
establish quality or price; the artifact keeps `cost_status` and quality
claims as not inferred. The audit and token totals report local,
`cheap_remote`, `premium_remote`, and combined `remote_only` buckets.

## Authority-aware live matrix

`eval/run_aggressive_live_matrix.py` runs a matched OpenCode experiment in
fresh temporary projects. It creates an ephemeral router configuration with a
bearer token and configures OpenCode to send
`X-Local-First-Tool-Authority: read_only` by default; pass
`--tool-authority execute` only for an explicitly approved disposable
write/execute experiment. It does not modify the user's OpenCode configuration
or this repository's fixtures. The runner pins the local response model
supplied by `--local-model` and uses the configured third-party backend as the
premium control.

Run the non-promotional pilot first, keeping its redacted result outside the
repository until it has passed the redaction check:

```bash
python3 eval/run_aggressive_live_matrix.py \
  --local-base-url "$LOCAL_BASE_URL" \
  --classifier-base-url "$CLASSIFIER_BASE_URL" \
  --local-model "$LOCAL_MODEL" \
  --phase pilot --repeats 5 \
  --auto --output /tmp/local-first-router-live-pilot.json
```

After any tuning is complete, run `--phase full` against the held-out set. The
output includes per-arm token buckets, latency, fallback/error counts, task
acceptance, per-task variance, same-routed/discriminative task counts,
Newcombe-Wilson uncertainty for quality, route authority observations, and a
per-gate table. Missing usage above the accounting threshold makes token gates
`not_evaluable`; it is never converted into an estimated token count. Pilot
results are explicitly non-evaluable for promotion. Full results still keep
the conservative profile as the default unless every pre-registered ADR 0011
gate passes on every repeat and dataset. Only redacted JSON and sanitized logs
may be retained under `eval/results/`; never put raw live output, endpoint
inventories, or provider credentials there.

Use `python3 eval/check_redaction.py` (included in `make check`) to verify
tracked evaluation JSON does not contain raw prompt/response or secret fields.

To repeat the validated execute-authority coverage experiment, use the same
environment variables plus a provider key in the environment:

```bash
export OPENCODE_KEY=your-provider-key
python3 eval/run_aggressive_live_matrix.py \
  --phase full --repeats 5 --arms aggressive_local \
  --tool-authority execute --auto --debug \
  --baseline eval/results/adr-0011-full-qwopus-pinned-usage-quality-2026-07-19.json \
  --local-base-url "$LOCAL_BASE_URL" \
  --classifier-base-url "$CLASSIFIER_BASE_URL" \
  --local-model "$LOCAL_MODEL" \
  --remote-base-url https://opencode.ai/zen/go/v1 \
  --remote-model deepseek-v4-flash \
  --remote-name opencode-go-premium \
  --remote-api-key-env OPENCODE_KEY \
  --cheap-base-url https://opencode.ai/zen/go/v1 \
  --cheap-model kimi-k2.7-code \
  --cheap-name opencode-go-cheap \
  --cheap-key-env OPENCODE_KEY \
  --output /tmp/router-aggressive-execute.json
```

This requires a compatible local model server, OpenCode, and access to the
configured remote provider. It is integration evidence, not a CI test; do not
run it against private data or commit its raw diagnostic output.

## OpenCode harness experiment

The router can be used as an OpenCode provider through the virtual model
`local-first-router`. This is important because OpenCode sends a model ID on
each request; the virtual ID enters normal routing and is not a backend model
override. Add a provider named `local-first-router` to the user's OpenCode
configuration with base URL `http://127.0.0.1:9000/v1`, then start the router
with a secret-free experiment config. Configure remote credentials through the
environment, never in the checked-in file.

Run a read-only harness task without `--auto` or `--pure`:

```bash
python3 eval/run_opencode_harness_experiment.py \
  --project-dir /path/to/small-fixture \
  --model local-first-router/local-first-router \
  --router-audit /tmp/local-first-router-opencode-audit.jsonl \
  --output eval/results/opencode-harness-read-only.json \
  --prompt 'Inspect this fixture and explain one small improvement. Do not edit files.'
```

Use `--agent explore` when testing OpenCode's read-only subagent behavior, or
`--agent build` for a full coding-agent trial. The default agent is OpenCode's
normal build agent.

The result records exit status, event types, duration, session IDs, and
sanitized router selections. Prompt text, responses, tool arguments, and raw
OpenCode events are not saved. Capability declarations in the runtime config
only make a backend eligible for the harness request; they are not measured
evidence that the model performs those capabilities well. Use a disposable
fixture first. Pass `--pure` only when intentionally testing without plugins or
MCP integrations, and opt into `--auto` only for a separately approved write
test.
