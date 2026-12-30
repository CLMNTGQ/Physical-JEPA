# AIDR-0013 · Preserve the failed primary energy comparison

Historical benchmark · closed · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

Changing the primary outcome after inspecting results would erase the distinction between probabilistic command contrasts and ordinary trajectory error.

## Decision

Keep the original seven standardized contrasts against command 0. Require at least 5% improvement over both command weighting and direct prediction, positive lower 95% limits, four of five paired wins against each, and lower trajectory error than the action mean. Resample whole families and paired fits.

## Consequences and review

The original comparison failed. Later signed-effect and deterministic diagnostics cannot replace it. A new primary requires a separate prospective design and independent evidence. Keep this failure visible when reporting successors.

## Evidence

[Original design](../research/microduck-design.md) · [Benchmark results](../research/microduck-results.md) · [Signed effect](0015-report-the-signed-material-intervention-alongside-ordinary-walking.md)

Original records · [AIDR-0013](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0013-keep-the-failed-primary-energy-comparison.md)
