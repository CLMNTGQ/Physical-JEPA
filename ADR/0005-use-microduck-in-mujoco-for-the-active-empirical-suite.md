# ADR-0005 · Use a pinned MicroDuck stack for robot experiments

Robot reference · release on hold · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

Reduced mechanisms isolate physical questions but cannot establish closed-loop gait or foot engagement. A change to the robot, gait checkpoint or servo model can change both.

## Decision

Use the Pollen Robotics ground-contact MicroDuck model, BAM M6 actuators and velstand v10 under MuJoCo for robot evidence. Pin external archives and the ONNX policy by revision and digest outside Git. Keep each collection’s versions, gains, clocks and lag in its own manifest.

## Consequences and review

The robot suite superseded the initial reduced-system reference. Later guided experiments have separate qualification. A stack change requires replay and an explicit compatibility review before combining results. Preserve asset attribution.

## Evidence

[Robot design](../research/microduck-design.md) · [Asset verification](../experiments/microduck/fetch.sh) · [Guided systems](0023-separate-controlled-guides.md)

Original records · [ADR-0005](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md) · [ADR-0006](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0006-pin-policy-and-actuator-dependencies-outside-git.md)
