# 11. Keep a frozen scoring path beside full regeneration

Date: 2026-12-21

## Status

Accepted

## Context

Reintegrating every step and retraining every fit would make a routine numerical audit unnecessarily expensive.

## Decision

Store family hashes and result tables in Git. Keep the 448 generated family files, neutral frames, transforms and 30 fitted state dictionaries in a checksum-verified external archive. Support separate run and score commands.

## Consequences

The unpacked archive reproduced the 18 CSV tables and the time-course figure on the recorded machine. Cross-platform graphics and floating point differences still require inspection. Archive access is needed for the shortcut.

**Evidence and related documents**

- [experiments/microduck/reproduce.sh](../experiments/microduck/reproduce.sh)
- [results/microduck/families.csv](../results/microduck/families.csv)
- [research/microduck-results.md](../research/microduck-results.md)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
