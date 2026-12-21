# 10. Fit a fixed shared target space on training trajectories

Date: 2026-12-21

## Status

Accepted

## Context

Comparing methods in unrelated latent spaces confounds the forecast with representation scale. The full motion includes pose channels unavailable to the history encoder.

## Decision

Center futures per action and time, scale the 26 channels using training residuals and fit a shared whitened 16-component PCA basis. Encode 20-channel proprioceptive records plus commands. Reconstruct physical predictions before comparing methods.

## Consequences

The two-stage model has privileged training targets and a finite-rank bottleneck. A low-variance physical response might disappear during projection. That mechanism is a hypothesis awaiting an audit.

**Evidence and related documents**

- [experiments/microduck/memory.py](../experiments/microduck/memory.py)
- [experiments/microduck/train.py](../experiments/microduck/train.py)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
