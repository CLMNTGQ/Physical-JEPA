# ADR-0016 · Share immutable MuJoCo results without a runtime dependency

Joint data contract · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

The two studies need comparable physical outcomes while retaining different input permissions. Importing the other checkout at runtime would couple reproducibility to its current state.

## Decision

Use checksummed file snapshots. Pin robot, controller, reset generator, surfaces, fork logic and evaluator schema for the shared bank. Compare implementation and data hashes before exchange. Each repository keeps an independent scorer and enforces its own input contract.

## Consequences and review

A shared bank retains its original exposure history. Sharing outcomes authorizes neither a forecast transfer nor a target observation. Revisit the format when action sequences, clocks, calibration lineage or roles change. This record is the common reference for both consumers.

## Evidence

[Shared design](../sweep/DESIGN.md) · [Producer replay](../sweep/README.md) · [Joint scorer](../sweep/joint.py) · [Consumer replay](https://github.com/CLMNTGQ/probe-or-step/blob/main/sweep/README.md)

Original records · [ADR-0016](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0016-share-mujoco-outcomes-without-a-runtime-dependency.md) · [Probe-or-Step ADR-0015](https://github.com/CLMNTGQ/probe-or-step/blob/07e424f136c0280404a8012cb564728bc7473f19/ADR/0015-share-mujoco-outcomes-without-a-runtime-dependency.md)
