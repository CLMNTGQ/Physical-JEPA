# ADR-0008 · Restore complete state before counterfactual branches

Robot reference · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

Restoring a pose alone leaves actuator memory, queued commands and random draws from another future. Those differences can masquerade as a material effect.

## Decision

Settle each reference edge from its own reset. Restore MuJoCo and mutable physical state, targets, torques, policy memory, command delays and random state before each matched command or surface branch. Keep reset ancestry with the evaluator.

## Consequences and review

Reject differences before a physical intervention can act. Test repeated replay and reversed branch order after every change to stored state, delay handling or the controller.

## Evidence

[Simulation](../experiments/microduck/simulator.py) · [Replay checks](../experiments/microduck/check.py)

Original records · [ADR-0008](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0008-restore-the-full-state-before-paired-branches.md)
