# ADR 0010: Use EmbeddingGemma as the default ambiguous-request signal

- Status: accepted
- Date: 2026-07-18

## Decision

Use a local EmbeddingGemma endpoint for ambiguous requests by default. The
embedding signal uses prefixed query/document inputs. A versioned local
k-nearest-neighbor artifact trained on development exemplars is preferred; the
small prototype set is a bootstrap fallback. A routine result supports a local
candidate only when similarity, margin, and calibrated confidence gates pass.
Otherwise the signal recommends escalation. Deterministic policy still has
final authority and high-risk fast paths never reach this classifier.

Keep the Qwen generative adapter and its evaluation artifacts, but require
`classifier.kind=generative` to select it.

## Evidence

On the initial 60-case fixture, nearest-prototype EmbeddingGemma classification
had 58.33% accuracy, 2.5% unsafe de-escalation, and low-millisecond p50
latency (11.14 ms in the saved run; repeat runs varied with local server
load). With the default `0.45` minimum similarity and `0.01` margin,
deterministic policy handled 18 local routes and 9 remote routes, leaving 33
ambiguous requests. The embedding signal supported 1/33 ambiguous local
candidates, escalated 19, and abstained on 13. A separate 30-case held-out set
supported 0 ambiguous local candidates. This is a measured operating point,
not a universal quality or cost claim.

## Consequences

- The default path avoids generative JSON latency and schema failures.
- Thresholds must be re-evaluated for each model, prototype set, and fixture.
- Safe local coverage is intentionally limited until broader measurements show
  that more traffic can be retained without unsafe de-escalation.
- Estimated cost savings remain unmeasured because task success and provider
  pricing are not established by this experiment.
- The artifact fingerprint must be included in route audit and evaluation
  output so threshold changes cannot silently reuse stale measurements.
