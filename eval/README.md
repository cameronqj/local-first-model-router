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
