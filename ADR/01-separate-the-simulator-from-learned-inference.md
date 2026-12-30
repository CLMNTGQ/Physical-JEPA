# ADR-01 · Separate inference from simulation and paired evaluation

Study contract · 21 December 2026

## Context

The simulator knows both possible outcomes, hidden material parameters and the pose. A joint inference call or a color-coded figure could silently reveal the answer.

## Decision

Generate trajectories offline. Present one authorized history at a time to the frozen predictor. Compute signed differences, projections of true futures and paired scores only inside the evaluator. Separate explanatory renders from visual inputs and hold the visible material appearance fixed in vision controls.

## Consequences and review

Inference can be replayed independently. Recheck masking, sibling independence, image leakage and the independent score calculation whenever the inputs or evaluator change.

## Evidence

[Observation checks](../experiments/microduck/check.py) · [Visual control](../experiments/microduck/transfer.py) · [Projection checks](../experiments/microduck/projection_check.py)
