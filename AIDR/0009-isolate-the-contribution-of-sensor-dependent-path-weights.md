# 9. Isolate the contribution of sensor-dependent path weights

Date: 2026-12-21

## Status

Accepted

## Context

An apparent improvement over disagreement could result from simply reading the command schedule.

## Decision

Ablate measurements only in the weighting network, leaving all sensor features accessible to the path encoder. Also remove the query from the gate and exchange the weights and log sum across paired worlds.

## Consequences

The sensor gate wins only one of five paired fits against the command gate. The evidence supports neither special reliability of its weights nor a general architectural advantage.

**Evidence and related documents**

- [research/reliability-design.md](../research/reliability-design.md)
- [experiments/microduck/train.py](../experiments/microduck/train.py)
- [results/microduck/paired.csv](../results/microduck/paired.csv)
- [f87cd2d · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/f87cd2db6f7144c28863b7759c117e6d10c53edc)
- [e18ee34 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/e18ee348d34ad48054bff642b893f182b8f24f06)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
