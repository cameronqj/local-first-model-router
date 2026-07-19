# Testing and evaluation

The required suite is hermetic: no credentials, network, GPU, live model, or
non-deterministic clock is needed. HTTP provider behavior uses injected mock
transports and the classifier uses deterministic fake results.

## Test layers

- catalog tests cover standard and llama.cpp router inventories, cache refresh,
  normalized metadata, and all lifecycle statuses;
- classifier tests cover valid schema output, malformed JSON, validation errors,
  timeout/failure, bounded direct endpoint behavior, and no router recursion;
- policy/routing tests cover fast paths, overrides, privacy, capabilities,
  confidence, health, fallback, and trace reason codes;
- API tests cover Chat Completions and Responses pass-through plus distinct
  routing/provider errors, structured capability parsing, optional ingress
  authentication, and redacted usage accounting; and
- metrics tests cover latency/throughput measurement without quality claims.

Run:

```bash
make check
```

The persistent configuration path is tested offline with secret values supplied
through environment variables and mock HTTP transports. A live smoke test may
use a real provider, but should report only status, selected backend/model,
response ID presence, finish reason, and redacted assistant content.

## Live evaluation

Live runs are optional integration evidence. Use a local llama.cpp-compatible
server and an explicitly configured remote endpoint. Record model, quantization,
context settings, hardware, prompt fixture version, route, latency, throughput,
capability probe result, and task success separately. Do not promote a live run
to a universal claim.

The default embedding signal should be evaluated as a risk/coverage curve:
report unsafe-de-escalation rate, safely handled local traffic, local candidate
rate, remote escalation rate, abstention rate, and p50/p95 latency. The
generative adapter should additionally report schema-valid rate, accuracy over
all cases, accuracy over valid cases, and schema failures count as routing
failures in all-case accuracy. Quality ranking, cost savings, and end-to-end
task success require separate benchmarks and are not established by routing
tests.

Evaluation reports distinguish deterministic local routes, deterministic remote
routes, ambiguous cases, embedding-supported local candidates, embedding
escalations, embedding abstentions, actual local executions, and actual remote
executions. Classification-only runs set execution counts to `null`; route
candidates must not be described as executions or savings.

Use `python3 eval/run_classifier_eval.py` with a model-specific output path.
For the embedding path, train a local prompt-redacted development artifact with
`python3 eval/train_embedding_knn.py --model MODEL --output PATH`, then evaluate
the held-out fixture separately. The artifact must not contain original
prompts. Query/document prefixes are part of the model version and should be
reported with results.
The checked-in aggregate result is prompt- and response-redacted so others can
repeat the same fixture against their preferred local model. The embedding
prototype runner reports schema validation as not applicable and measures
embedding request success instead. The development fixture is not used as a
held-out result; use `eval/classifier_cases_held_out.json` for the separate
held-out run.
