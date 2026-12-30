# AIDR-0019 · Use an action-conditioned JEPA with a learned target

Model architecture · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

The earlier fixed PCA target could discard a low-variance physical effect. A shared learned target enables a direct test of predictive embeddings.

## Decision

Use a context encoder and action-conditioned predictor. Stop gradients through a target encoder updated by exponential moving average. Preserve the variance check and compare paired and unpaired losses against a frozen random teacher and direct prediction. Fit the physical reader on training codes after freezing the model.

## Consequences and review

Keep true futures out of inference. The fixed-horizon implementation and prospective recurrent design have separate evidence. A different target update, added supervision or reader training path requires a new attribution check.

## Evidence

[Implemented model](../research/jepa-architecture.md) · [Paired design](../sweep/DESIGN.md) · [Reader attribution](0003-disentangle-predictor-accuracy-from-decoder-compatibility.md)

Original records · [AIDR-0019](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0019-evaluate-a-learned-ema-target-on-paired-futures.md)
