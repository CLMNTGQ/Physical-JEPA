# 22. Test observations after a switch

26 December 2026

## Status

Accepted for development. Stop the tested correction.

## Context

The earlier latent gain on constant commands did not predict which method would have smaller physical error. Fourteen switched sequences lacked post-switch sensor readings.

## Decision

Use the historical 60 + 20 branch replay and the five frozen JEPA exports. Fit a low-rank correction and readers on separate families and loads. Require improvement over zero and matched controls on the change in future sensor response, while protecting ordinary XY accuracy. Keep the original benchmark in force.

## Consequences

The [sensor test](../research/switch.md) fails against zero and the ordinary XY comparison fails against the frozen approximation. Variance filtering also performs slightly better on the XY switch effect. The clock and observable differ from a future 50 + 70 controller. Keep the restored observations as development evidence. Do not scale this correction or transfer it into Probe-or-Step.

A [post hoc calibration check](../research/switch-scale.md) recovers a sensor advantage over zero. Calibrated direct regression wins on both blocks. Preserve the unscaled result and use the calibrated direct forecast as a comparator in subsequent work.

[Replay design](../research/switch-replay-design.md) · [Forecast design](../research/switch-design.md) · [Scores](../sweep/switch/summary.csv)
