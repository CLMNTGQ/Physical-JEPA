# 9. Count physical contacts and preserve full trajectories

Date: 2026-12-21

## Status

Accepted

## Context

A forward command sometimes barely moves the robot. Inferring contact from the requested velocity or the final frame would assign false evidence.

## Decision

Check foot collision against the far tile every 5 ms. Store the first 20 ms window containing contact or 81 for none. Save eight snapshots per 1.6 s record with 26 trace channels and 22 pose coordinates. Keep short moves and failures.

## Consequences

Each of 70 branches per family can be replayed and stratified by contact exposure. Derived sensors may lag the rendered post-integration pose by one 5 ms step.

**Evidence and related documents**

- [experiments/microduck/bank.py](../experiments/microduck/bank.py)
- [experiments/microduck/simulator.py](../experiments/microduck/simulator.py)
- [results/microduck/actions.csv](../results/microduck/actions.csv)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
