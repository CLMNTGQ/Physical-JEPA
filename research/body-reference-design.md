# Can an independent body measurement explain the failure at extreme loads?

28 December 2026 · Follow-up after the [mean-template audit](hidden-state.md), before the new comparisons. Only the original reduced fixture tables are eligible. No training or robot access. The failed transfer could reflect a simple load-dependent offset. Test that explanation before proposing any change to the JEPA.

## Freeze the inputs and comparisons

Retain every level, law, pulse, spring setting, held load, rest label, original 0/20/60/120/600 ms cutoff and ordered pair of distinct integration steps. Given two source loads, construct a predicted trunk trajectory separately for each rest label using an affine combination of those two references. Keep the same source step for both. Compare three fixed choices for the weight on the second load.

1. Equal weight 0.5 reproduces the original mean reader.
2. Body reference. For each load use only the downward trunk speed at 20 ms of the 4 N, elastic, extra-spring-disabled, 100 ms rest trial on that level. All contacts occur later. The reference is available before the query, even at cutoff zero. For source loads use their source step. For the query use its test step. The speed is independent of the preparation. Verify exact equality across materials, gap settings and rests on each driven pre-contact path. Use the fractional position of the query speed between the two reference speeds. Do not clip extrapolation. This scalar measures response to a known force without consuming a payload label, time after contact or hidden plate state.
3. Privileged load. Replace speed by exact added mass in the same formula. Retain the two extremes, including extrapolation. This is a comparator, with no guarantee of optimal accuracy.

Condition on level, law, gap and pulse for all three as in the earlier diagnostic. Require a nonzero speed denominator. Selecting a held group is evaluator bookkeeping. Only scalar readings and labelled reference trajectories enter the second calculation. These idealized reference velocities are unavailable in the walking study. The same deterministic pre-contact segment can recur, including on the elastic control. No independence or noise robustness is assumed.

## Two distinct evaluations

- Classify preparation from the observed trunk path through each cutoff by squared Euclidean distance to the two predictions. Give half credit for a tie. Reproduce the original accuracy, the pre-contact tie and the elastic null. A robust rescue at 600 ms requires improvement on **both** extreme loads on **both** fixtures with the speed rule.
- Without any query trajectory, forecast trunk travel at each cutoff from the reference measurements alone. Compare a revealed preparation (diagnostic) and the equal mixture of the two predicted paths (independent preparation). Report RMSE separately per load and pooled over rest, pulse, gap and six step directions. Require the speed rule to reduce mixture RMSE at 600 ms at both extremes on both levels before attributing part of the prediction error to missing load compensation. A gain in this average need not entail recovery of the individual preparation.

Retain failures, all comparisons and the exact-mass reference. Do not use any of these results as study margins, an input contract or permission to train.
