# 7. Control payload and ground response at a seam

Date: 2026-12-21

## Status

Accepted

## Context

A new load can alter torque demand and contact state. A change in visual appearance could also reveal the answer without any dynamics.

## Decision

Update trunk mass and inertia for a spherical internal ballast. Use adjacent level boxes at a fixed seam. The far box varies both solver time constant and sliding friction. Reject references identical to either query setting and discard the early collection that duplicated one condition.

## Consequences

The design isolates a joint intervention. It cannot attribute an effect to friction alone. The launch material matches A, so the held-out unit is the load paired with the whole scene.

**Evidence and related documents**

- [experiments/microduck/simulator.py](../experiments/microduck/simulator.py)
- [experiments/microduck/bank.py](../experiments/microduck/bank.py)
- [research/microduck-results.md](../research/microduck-results.md)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
