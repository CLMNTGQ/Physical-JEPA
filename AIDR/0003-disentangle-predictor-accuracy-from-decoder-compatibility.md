# 3. Disentangle predictor accuracy from decoder compatibility

Date: 2026-12-21

## Status

Accepted

## Context

A new predictor changes the distribution seen by a decoder trained on earlier forecasts. Substituting true futures may therefore raise regret.

## Decision

Compare an initial predictor, the updated predictor with the original decoder, a matched decoder refit and privileged substitution. On MicroDuck repeat at widths 1, 8, 16 and 32 for 0.8 s and 1.6 s futures, with sensor and image histories.

## Consequences

The update lowers latent MSE in 15 of 24 configurations. Regret can move either way. Substituted truth diagnoses mismatch and is excluded from deployed rankings.

**Evidence and related documents**

- [experiments/microduck/transfer.py](../experiments/microduck/transfer.py)
- [results/microduck/transfer.csv](../results/microduck/transfer.csv)
- [results/microduck/decisions.csv](../results/microduck/decisions.csv)
- [9535bae · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/9535bae918ac4bc1c28be75870a7e57cf3a07169)
- [cd9bf2d · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/cd9bf2d0646b572d6de54ce9aedc92297598a979)
- [2d3d050 · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/2d3d0500cf2d68add998011521a48ba554e2410f)
- [75ccdff · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/75ccdff8dbc4d4a772f49f5af4b79795c4b11631)
- [4eb35c3 · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/4eb35c376fc88993aa2a8187a806c260714be883)
- [91bec1e · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/91bec1e3b6deddc4916d8a2ca2ead14c57698d90)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
