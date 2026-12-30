# ADR-0023 · Evaluate controlled guides independently of the robot

Controlled development · First recorded 29 December 2026 · Reviewed 30 December 2026

## Context

Walking remains sensitive to integration step size. Blocking every physical test on gait convergence would prevent isolated checks of mechanical recombination.

## Decision

Keep a deterministic guide solver in the study. Validate it offline against pinned independent MuJoCo tables. Supply noisy displacement histories in fixed reference roles and isolate true laws, parameters and answers in the evaluator. Maintain separate seeds, scripts and checksums from walking.

## Consequences and review

Agreement applies to the tested grid only. Keep guide examples out of robot fitting, qualification and confirmation. Revisit the comparison when the equations, sample clock or interface change.

## Evidence

[Guide protocol](../fixtures/DESIGN.md) · [Study replay](../fixtures/README.md) · [Engineering boundary](https://github.com/CLMNTGQ/Demiurge/blob/main/ADR/0005-guided-contact-fixtures.md)

Original records · [ADR-0020 · guided systems](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0020-separate-controlled-guides.md)
