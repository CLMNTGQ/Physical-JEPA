# 18. Keep projected ridge as a control for the target

Date: 2026-12-21

## Status

Accepted

Follows [AIDR-0017](0017-locate-attenuation-before-changing-the-predictor.md).

## Context

At 1.6 s all six responsive actions lose magnitude under the true-future projection. A learned forecast loses more. For command 2 the reconstruction correlates at 0.900 with the measured effect, yet each forecast fit has negative correlation. The projection residual and the remaining residual interact in the physical coordinate.

## Decision

Keep the original signed comparison and add the training-only ridge prediction passed through the same 16-coordinate projection. Retain the cross term and both zero-response commands. Prioritize a single target-basis experiment for review in 2A. Keep predictor capacity fixed and require an improvement on the actual forecast with a trajectory safeguard.

## Consequences

Over all eight commands the projected linear control reaches 3.178 mm terminal RMSE and the learned model 3.608 mm. Compression alone is insufficient to explain the failure. Better privileged reconstruction alone would leave the learning claim open. The primary energy comparison remains failed. This choice introduces no new fit or confirmation data.

**Evidence and related documents**

- [Development audit](../research/projection-audit.md)
- [Terminal comparisons](../results/microduck/projection_terminal.csv)
- [Decision on the original screen](0013-keep-the-failed-primary-energy-comparison.md)
