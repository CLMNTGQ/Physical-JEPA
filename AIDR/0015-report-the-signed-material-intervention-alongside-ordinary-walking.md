# AIDR-0015 · Measure signed physical effects and their interactions

Physical evaluation · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

A forecast can reproduce the average gait while missing the effect of changing the support. Correct marginal magnitudes can conceal an incorrect sign.

## Decision

Predict each support independently. Form signed differences in the evaluator. Report RMS response magnitude, signed-effect RMSE and ordinary trajectory accuracy separately. Compare against zero and linear prediction. For a load interaction, difference the support effects across matched loads and verify repeatability across launches before fitting.

## Consequences and review

Report action dependence separately from a common offset. A contact diagnostic cannot replace the registered energy comparison. Review the target if the physical intervention, error units or independent launch definition changes.

## Evidence

[Interaction analysis](../research/interaction.md) · [Load controls](../research/body.md) · [Historical criterion](0013-keep-the-failed-primary-energy-comparison.md)

Original records · [AIDR-0015](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0015-report-the-signed-material-intervention-alongside-ordinary-walking.md) · [AIDR-0023](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0023-check-load-interactions-before-training.md)
