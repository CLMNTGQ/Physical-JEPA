# AIDR-04 · Split by family and retain every fit

Evidence policy · 21 December 2026

## Context

Commands, sibling worlds and repeated launches are correlated. Splitting rows or selecting the best initialization would overstate independent evidence.

## Decision

Assign entire families to fitting, calibration and evaluation before creating windows. Pair initializations across candidates, retain every prescribed fit and resample at the family level. Record seeds, training budgets, failed fits and previous exposure in the study protocol.

## Consequences and review

New scores on reused families remain development evidence. Review independence before changing the reset process, family definition or evaluation split. Do not use evaluation results to select a checkpoint.

## Evidence

[Original split](../research/microduck-design.md) · [Training implementation](../experiments/microduck/train.py) · [Controlled replication](../mode_test/DESIGN.md)
