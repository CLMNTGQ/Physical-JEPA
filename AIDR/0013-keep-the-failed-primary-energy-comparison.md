# 13. Keep the failed primary energy comparison

Date: 2026-12-21

## Status

Accepted

## Context

Mean trajectory error and probabilistic action-contrast quality can rank models differently. Post hoc metric selection would obscure the hypothesis.

## Decision

Use command 0 as the reference for seven standardized action contrasts. Require at least 5% gain against both command weighting and direct prediction, positive lower 95% limits, four of five paired wins for each and lower trajectory error than the action mean. Resample whole families and paired fits.

## Consequences

Neither primary comparison passes. The gain against direct prediction is about 0.44%. The sensor gate and command gate are effectively tied. Comparisons with deterministic ridge and retrieval require separate point metrics.

**Evidence and related documents**

- [research/microduck-design.md](../research/microduck-design.md)
- [results/microduck/paired.csv](../results/microduck/paired.csv)
- [results/microduck/mean.csv](../results/microduck/mean.csv)
- [e45eb96 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/e45eb9625860bb5a719166362e72329df795638a)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
