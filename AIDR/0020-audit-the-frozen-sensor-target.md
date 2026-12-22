# 20. Audit the frozen sensor target

Date: 2026-12-22

## Status

Accepted

## Context

The paired EMA JEPA missed the signed-effect benchmark. A weak source signal, a poor target and reader, or an inaccurate predictor could contribute.

## Decision

Keep all five fits and all eight commands. Check the three final reference walks independently of the model. Reconstruct the unavailable true futures only for evaluation. Compare the saved teacher and reader with the original prediction and direct XY on the same exposed families. Exchange resets and resample whole families.

## Consequences

The arc contains some floor information. Even the true-future reader has higher mean error than the direct predictor. Its modest advantage over the JEPA reverses when launches are exchanged. Test repeatable target information before scaling the predictor. These simulation diagnostics leave the original decision and confirmation status unchanged.

**Evidence and related documents**

- [Design and scope amendment](../research/paired-replay-design.md)
- [Development findings and reproduction](../research/paired-replay.md)
- [Prior target decision](0019-evaluate-a-learned-ema-target-on-paired-futures.md)
