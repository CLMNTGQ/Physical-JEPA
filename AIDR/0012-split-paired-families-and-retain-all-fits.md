# 12. Split paired families and retain all fits

Date: 2026-12-21

## Status

Accepted

## Context

Two tile worlds, multiple commands and repeated readings from one launch are statistically dependent.

## Decision

Use IDs 0–255 for training, 256–319 for calibration or separate decoder fitting and 320–447 for development evaluation. Keep both worlds together. Use five paired seeds 62181–62185, 420 updates, batch size 48 and no checkpoint selection.

## Consequences

The independent development count is 128 families. Thirty neural fits share one training population. Keep all seed-level scores and prohibit rebranding these families as a fresh confirmation sample.

**Evidence and related documents**

- [research/microduck-design.md](../research/microduck-design.md)
- [experiments/microduck/train.py](../experiments/microduck/train.py)
- [results/microduck/families.csv](../results/microduck/families.csv)
- [e45eb96 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/e45eb9625860bb5a719166362e72329df795638a)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
