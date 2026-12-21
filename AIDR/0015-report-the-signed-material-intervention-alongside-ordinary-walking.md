# 15. Report the signed material intervention alongside ordinary walking

Date: 2026-12-21

## Status

Accepted

## Context

A controller can predict most of the gait from a command while missing the response to changing the floor.

## Decision

Predict each tile independently, then pair outputs for evaluation. Distinguish the RMS magnitude of each response from the RMSE of predicted minus measured signed differences. Report command 2 as a contact diagnostic alongside all actions, with zero and ridge controls.

## Consequences

Measured and predicted magnitudes are 5.242 and 1.255 mm. Signed change RMSE is 5.434 mm versus 4.635 mm for ridge. The difference of magnitudes is not the signed prediction error. This diagnostic cannot replace the primary result.

**Evidence and related documents**

- [results/microduck/time_course.csv](../results/microduck/time_course.csv)
- [results/microduck/tile_effect.csv](../results/microduck/tile_effect.csv)
- [results/microduck/actions.csv](../results/microduck/actions.csv)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
