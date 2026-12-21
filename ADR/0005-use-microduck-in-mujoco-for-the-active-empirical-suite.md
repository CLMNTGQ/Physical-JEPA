# 5. Use MicroDuck in MuJoCo for the active empirical suite

Date: 2026-12-21

## Status

Accepted

Supersedes [ADR-0003](0003-run-the-first-mechanics-studies-on-reduced-systems.md)

## Context

The previous analytical controls have no closed-loop gait and cannot test actual foot engagement with a second tile.

## Decision

Use Pollen Robotics’ ground-contact MicroDuck MJCF, BAM M6 actuators and velstand v10 with MuJoCo 3.10.0. Carry over research questions as walking experiments. Archive the earlier mechanisms, their proofs and their own scores.

## Consequences

All active comparisons share the same robot physics. Translation changes the task, invalidating a numerical comparison to the old grasp and spring results. Hardware performance remains unknown.

**Evidence and related documents**

- [research/microduck-design.md](../research/microduck-design.md)
- [research/microduck-results.md](../research/microduck-results.md)
- [e45eb96 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/e45eb9625860bb5a719166362e72329df795638a)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
