# 8. Restore the full state before paired branches

Date: 2026-12-21

## Status

Accepted

## Context

A copied pose alone loses actuator history, walking policy state and pending commands. Such differences could masquerade as a floor effect.

## Decision

Settle each historical edge with its own reset, then preserve MuJoCo data, motor targets and torques, command delay queue and random state, policy action and mutable friction terms. Restore before every command and tile branch.

## Consequences

Differences before the first far-tile contact are an integrity failure. Reverse-order and repeat replays check for contamination, at the cost of extra stored state during generation.

**Evidence and related documents**

- [experiments/microduck/simulator.py](../experiments/microduck/simulator.py)
- [experiments/microduck/check.py](../experiments/microduck/check.py)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
