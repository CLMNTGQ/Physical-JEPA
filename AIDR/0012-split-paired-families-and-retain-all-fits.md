# AIDR-0012 · Split by family and retain every fit

Evidence policy · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

Commands, sibling worlds and repeated launches are correlated. Splitting rows or selecting the best initialization would overstate independent evidence.

## Decision

Assign entire families to fitting, calibration and evaluation before creating windows. Pair initializations across candidates, retain every prescribed fit and resample at the family level. Record seeds, training budgets, failed fits and previous exposure in the study protocol.

## Consequences and review

New scores on reused families remain development evidence. Review independence before changing the reset process, family definition or evaluation split. Do not use evaluation results to select a checkpoint.

## Evidence

[Original split](../research/microduck-design.md) · [Training implementation](../experiments/microduck/train.py) · [Controlled replication](../mode_test/DESIGN.md)

Original records · [AIDR-0012](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0012-split-paired-families-and-retain-all-fits.md)
