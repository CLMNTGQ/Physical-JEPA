# 6. Pin policy and actuator dependencies outside Git

Date: 2026-12-21

## Status

Accepted

## Context

A different gait checkpoint or servo model changes closed-loop motion even when the learner and commands are unchanged.

## Decision

Fetch the two source archives and the ONNX checkpoint by pinned revision and verify their SHA-256 values. Use the CPU runtime, 200 Hz physics, 50 Hz policy updates, firmware gain 200 and a 3–6 substep lag. Keep meshes and policy weights out of the repository.

## Consequences

A fresh collection depends on external artifacts. Frozen scoring can run without fetching them. Record attribution and the license for the MicroDuck renderings when sharing illustrations.

**Evidence and related documents**

- [experiments/microduck/fetch.sh](../experiments/microduck/fetch.sh)
- [experiments/microduck/requirements.txt](../experiments/microduck/requirements.txt)
- [experiments/microduck/simulator.py](../experiments/microduck/simulator.py)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
