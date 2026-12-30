# ADR-0011 · Support frozen scoring and complete regeneration

Reproducibility · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

A single path through simulation and learning makes routine audits expensive. Aggregate scores alone cannot reveal which actions actually loaded a surface or how fits varied.

## Decision

Provide separate generation and scoring paths. Retain family and per-fit forecast hashes, trajectories or verified archive references, observed contacts, failures and per-family losses. Freeze predictions before matched mechanical comparisons. Record the sensor clock and contact definition with each bank.

## Consequences and review

Recomputing a score checks the arithmetic. Recovering a trajectory or inspecting the input boundary may require the original archive or full regeneration. Review the replay contract before changing storage, sampling or the scored quantity.

## Evidence

[Robot replay](../experiments/microduck/reproduce.sh) · [Guide replay](../mode_test/README.md) · [Frozen forecasts](../use23/README.md)

Original records · [ADR-0011](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) · [ADR-0009](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0009-count-physical-contacts-and-preserve-full-trajectories.md) · [ADR-0021](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0021-freeze-guide-forecasts.md)
