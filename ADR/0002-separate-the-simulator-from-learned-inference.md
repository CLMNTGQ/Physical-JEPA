# 2. Separate the simulator from learned inference

Date: 2026-12-21

## Status

Accepted

## Context

The simulator knows physical parameters and outcomes that a deployed predictor would never receive at the first choice.

## Decision

Generate complete records offline. Present a restricted historical view to the learner and let an evaluator join it with future trajectories for scoring. Keep simulation, fitting, scoring and visualization in separate modules.

## Consequences

Prediction can be rerun without stepping physics. The data store contains privileged information, so masks and branch-index tests must guard the interface.

**Evidence and related documents**

- [experiments/microduck/memory.py](../experiments/microduck/memory.py)
- [experiments/microduck/check.py](../experiments/microduck/check.py)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
