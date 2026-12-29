# 28. Compare a learned target with fixed coordinates and direct effect prediction

29 December 2026 · Development candidate stopped · [Design](../mode_test/DESIGN.md)

## Context

The earlier difference-loss predictor beat one direct trajectory model on a coupled system. A moving target, auxiliary losses or the choice of a full trajectory objective could explain this ordering.

## Decision

Compare the same predictor with an identical initial teacher kept fixed and the context encoder trainable. Preserve ordinary JEPA and trajectory predictors with and without difference losses. Include a direct network trained solely on the signed 200 ms effect. Score its two independent outputs only through their difference at that time. Keep a random untrained encoder separate from the learner trained against a random teacher.

## Consequences

Updating the target helps against the frozen teacher. The full candidate fails against simpler methods and fails the matched mechanical change test. The [forecast](../research/mode-transfer.md) and [representation](../research/mode-latent.md) results close this branch. Retain the signed network for single-time comparisons and the ordinary kernel for trajectory forecasts. No architecture promotion.
