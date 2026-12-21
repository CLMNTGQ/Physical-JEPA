# 14. Calibrate forward intervals and audit risk separately

Date: 2026-12-21

## Status

Accepted

## Context

Contact detection, narrow intervals and low realized error are different capabilities.

## Decision

For command 2 use the larger scaled residual across the two worlds, a 0.25 mm scale floor and the 59th order statistic across 64 calibration families. Assess coverage, exposure and width. Probe frozen memories for historical contact. Repeat independent noise and common offsets eight times offline.

## Consequences

Contact is partly readable. Spread has weak rank association with realized error. Per-layout recalibration limits interpretations of width contraction. Offline perturbations leave the actual gait unchanged.

**Evidence and related documents**

- [experiments/microduck/diagnostics.py](../experiments/microduck/diagnostics.py)
- [results/microduck/intervals.csv](../results/microduck/intervals.csv)
- [results/microduck/readouts.csv](../results/microduck/readouts.csv)
- [results/microduck/risk.csv](../results/microduck/risk.csv)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
