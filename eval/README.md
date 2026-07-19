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

Compare `schema_valid_rate` before interpreting intent accuracy. A model that
does not produce schema-valid classifications is not ready to be trusted as the
primary classifier. Results are evidence for this fixture only, not a universal
model-quality ranking.
