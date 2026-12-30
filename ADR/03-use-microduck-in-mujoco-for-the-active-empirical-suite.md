# ADR-03 · Use a pinned MicroDuck stack for robot experiments

Robot reference · release on hold · 21 December 2026

## Context

Reduced mechanisms isolate physical questions but cannot establish closed-loop gait or foot engagement. A change to the robot, gait checkpoint or servo model can change both.

## Decision

Use the Pollen Robotics ground-contact MicroDuck model, BAM M6 actuators and velstand v10 under MuJoCo for robot evidence. Pin external archives and the ONNX policy by revision and digest outside Git. Keep each collection’s versions, gains, clocks and lag in its own manifest.

## Consequences and review

The robot suite superseded the initial reduced-system reference. Later guided experiments have separate qualification. A stack change requires replay and an explicit compatibility review before combining results. Preserve asset attribution.

## Evidence

[Robot design](../research/microduck-design.md) · [Asset verification](../experiments/microduck/fetch.sh) · [Guided systems](09-separate-controlled-guides.md)
