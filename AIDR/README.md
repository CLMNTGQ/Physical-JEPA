# AI Decision Records · Physical-JEPA

[Plan](../nextstep.md) · [Other register](../ADR/README.md) · [Companion AIDR](https://github.com/CLMNTGQ/probe-or-step/tree/main/AIDR) · [Paper](../paper/main.pdf)

This register covers model choices, observations, learning objectives, metrics and stopping decisions. The date is when the record was written. Linked commits establish the original sequence. Older choices are reconstructed from the cited files and grouped by decision. Accepted means that the choice was used in its stated study. It does not imply a positive result, a frozen confirmatory protocol or release approval. A proposed entry has no experimental result.

| ID | Decision | Status |
| --- | --- | --- |
| [AIDR-0001](0001-make-unseen-physical-combinations-the-primary-question.md) | Make unseen physical combinations the primary question | Accepted |
| [AIDR-0002](0002-test-scalar-memory-against-direct-decision-learning.md) | Test scalar memory against direct decision learning | Accepted |
| [AIDR-0003](0003-disentangle-predictor-accuracy-from-decoder-compatibility.md) | Disentangle predictor accuracy from decoder compatibility | Accepted |
| [AIDR-0004](0004-test-compositional-memory-beyond-training-path-length.md) | Test compositional memory beyond training path length | Accepted |
| [AIDR-0005](0005-distinguish-repeated-from-independent-evidence.md) | Distinguish repeated from independent evidence | Accepted |
| [AIDR-0006](0006-bound-what-identical-histories-can-reveal.md) | Bound what identical histories can reveal | Accepted |
| [AIDR-0007](0007-break-the-association-between-past-and-future-materials.md) | Break the association between past and future materials | Accepted |
| [AIDR-0008](0008-reallocate-commands-at-a-fixed-evidence-budget.md) | Reallocate commands at a fixed evidence budget | Accepted |
| [AIDR-0009](0009-isolate-the-contribution-of-sensor-dependent-path-weights.md) | Isolate the contribution of sensor-dependent path weights | Accepted |
| [AIDR-0010](0010-fit-a-fixed-shared-target-space-on-training-trajectories.md) | Fit a fixed shared target space on training trajectories | Accepted |
| [AIDR-0011](0011-model-action-forecasts-jointly.md) | Model action forecasts jointly | Accepted |
| [AIDR-0012](0012-split-paired-families-and-retain-all-fits.md) | Split paired families and retain all fits | Accepted |
| [AIDR-0013](0013-keep-the-failed-primary-energy-comparison.md) | Keep the failed primary energy comparison | Accepted |
| [AIDR-0014](0014-calibrate-forward-intervals-and-audit-risk-separately.md) | Calibrate forward intervals and audit risk separately | Accepted |
| [AIDR-0015](0015-report-the-signed-material-intervention-alongside-ordinary-walking.md) | Report the signed material intervention alongside ordinary walking | Accepted |
| [AIDR-0016](0016-bound-the-value-of-revealing-only-the-tile.md) | Bound the value of revealing only the tile | Accepted |
| [AIDR-0017](0017-locate-attenuation-before-changing-the-predictor.md) | Locate attenuation before changing the predictor | Accepted |
| [AIDR-0018](0018-keep-projected-ridge-as-a-control-for-the-target.md) | Keep projected ridge as a control for the target | Accepted |
| [AIDR-0019](0019-evaluate-a-learned-ema-target-on-paired-futures.md) | Evaluate a learned EMA target on paired futures | Accepted |
| [AIDR-0020](0020-audit-the-frozen-sensor-target.md) | Audit the frozen sensor target | Accepted |
| [AIDR-0021](0021-test-repeatable-latent-corrections.md) | Test repeatable latent corrections | Accepted for development |
| [AIDR-0022](0022-test-observations-after-a-switch.md) | Test observations after a switch | Accepted for development |
| [AIDR-0023](0023-check-load-interactions-before-training.md) | Check load interactions with frozen targets and a shared reader | Diagnostic accepted, training on hold |
| [AIDR-0024](0024-test-centred-interaction-alignment.md) | Align centred interactions across launches | Proposed, training on hold |
| [AIDR-0025](0025-require-action-transfer-controls.md) | Separate load recognition and transfer to a different movement | Development controls accepted, training on hold |
| [AIDR-0026](0026-isolate-physical-action-response.md) | Isolate the predictor contribution to the physical action response | Development controls accepted, training on hold |
| [AIDR-0027](0027-test-physical-differences.md) | Test predictive embeddings of physical differences | Combined candidate stopped, individual loss exploratory |
| [AIDR-0028](0028-compare-signed-and-frozen-targets.md) | Compare direct signed prediction and a frozen target | Candidate stopped |
| [AIDR-0029](0029-score-threshold-response-by-command.md) | Score threshold response by command | Development diagnostic complete |

## Add a decision

Follow [adr-tools](https://github.com/npryce/adr-tools) and the [local template](templates/template.md). Use the next available four-digit filename from inside AIDR. The registers have separate counters. When replacing an earlier choice, retain the original evidence, link the two statuses and update this index. For a proposal change the default status to Proposed before committing.

```bash
cd AIDR
adr new "Describe one concrete choice"
```
