# 17. Locate attenuation before changing the predictor

Date: 2026-12-21

## Status

Accepted

## Context

The predicted change from swapping tiles is much smaller than the measured change. The existing model combines target compression and learned dynamics.

## Decision

Reconstruct each measured future through the fixed target basis before comparing the predicted embeddings. Evaluate one change to the failing stage only after that attribution and compare with ridge and direct traces.

## Consequences

The projection is privileged. Both stages attenuate the terminal response. The control in [AIDR-0018](0018-keep-projected-ridge-as-a-control-for-the-target.md) tests whether the same basis alone explains forecast failure. No new fit or confirmation followed.

**Evidence and related documents**

- [Development 1A](../research/projection-audit.md)
- [nextstep.md](../nextstep.md)
- [results/microduck/time_course.csv](../results/microduck/time_course.csv)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
