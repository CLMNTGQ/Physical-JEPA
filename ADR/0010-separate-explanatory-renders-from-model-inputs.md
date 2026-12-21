# 10. Separate explanatory renders from model inputs

Date: 2026-12-21

## Status

Accepted

## Context

Colored surfaces make the comparison legible to readers but would disclose the tile identity to an image-based estimator.

## Decision

Render the recorded generalized coordinates. Use color on the two manuscript plates only. Hold visual material appearance constant for the separate 48 by 36 grayscale control on observed path A, using the last instant of command 2.

## Consequences

Visual and sensor controls can be compared at the same instants. This tests one external view, with no onboard vision or video pretraining claim. The scored target images never enter the visual control.

**Evidence and related documents**

- [experiments/microduck/render.py](../experiments/microduck/render.py)
- [experiments/microduck/transfer.py](../experiments/microduck/transfer.py)
- [paper/figures/microduck.jpg](../paper/figures/microduck.jpg)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
