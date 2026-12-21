# 16. Bound the value of revealing only the tile

Date: 2026-12-21

## Status

Accepted

## Context

Prediction error matters to a controller only when a different feasible action changes utility. An unknown floor is one source of uncertainty.

## Decision

Use both known cost matrices and an equal prior. Compare the minimum expected distance to the expected minimum over eight commands and five goals. Label this added analysis privileged and exploratory.

## Consequences

At least one best action changes in 20 of 128 families, but mean avoided distance is only 0.029 mm. Time, motion and other unknowns are outside the bound. A paid probing study requires separate evaluation.

**Evidence and related documents**

- [experiments/microduck/value.py](../experiments/microduck/value.py)
- [results/microduck/information.csv](../results/microduck/information.csv)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
