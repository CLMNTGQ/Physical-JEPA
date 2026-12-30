# ADR-0002 · Separate inference from simulation and paired evaluation

Study contract · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

The simulator knows both possible outcomes, hidden material parameters and the pose. A joint inference call or a color-coded figure could silently reveal the answer.

## Decision

Generate trajectories offline. Present one authorized history at a time to the frozen predictor. Compute signed differences, projections of true futures and paired scores only inside the evaluator. Separate explanatory renders from visual inputs and hold the visible material appearance fixed in vision controls.

## Consequences and review

Inference can be replayed independently. Recheck masking, sibling independence, image leakage and the independent score calculation whenever the inputs or evaluator change.

## Evidence

[Observation checks](../experiments/microduck/check.py) · [Visual control](../experiments/microduck/transfer.py) · [Projection checks](../experiments/microduck/projection_check.py)

Original records · [ADR-0002](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0002-separate-the-simulator-from-learned-inference.md) · [ADR-0010](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0010-separate-explanatory-renders-from-model-inputs.md) · [ADR-0015](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0015-separate-forecast-generation-from-projection-scoring.md)
