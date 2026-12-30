# AIDR-0027 · Test difference losses with one shared physical reader

Controlled guides · combined candidate stopped · First recorded 29 December 2026 · Reviewed 30 December 2026

## Context

A separate reader per command may produce the apparent response even if the learned representation carries little action dependence.

## Decision

Use one frozen shared reader with the action-conditioned EMA model for the guide comparison. Form physical contrasts only across paired training examples or independently produced evaluation outputs. Include direct, recurrent and kernel controls at matched observation budgets. Disclose the extra assumptions of equation inversion.

## Consequences and review

The combined configuration was stopped. An isolated difference loss remains exploratory. A local win requires a matched replication before promotion. Revisit only with a proposed mechanism and an independently defined comparison.

## Evidence

[Controlled design](../fixtures/DESIGN.md) · [Results](../research/fixture-learning.md) · [Matched controls](../fixtures/MATCHED-DESIGN.md)

Original records · [AIDR-0027](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0027-test-physical-differences.md)
