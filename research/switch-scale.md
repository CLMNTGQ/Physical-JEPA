# Shrinkage helps both forecasts

26 December 2026 · Post hoc development diagnostic · [Design before calibration](switch-scale-design.md) · [Unscaled result](switch.md) · [All scores](../sweep/switch_scale/summary.csv)

**The effect of a switch is partly predictable from other walks. Direct regression makes better use of those walks in this test.** Reducing the amplitude of the forecast improves the corrected JEPA approximation over zero in both family blocks. Direct regression improves more and has smaller sensor error in both blocks. Omitting the JEPA predictor term while keeping its target encoder and readers gives almost the same result as the proposed correction.

| Method | Before calibration | Calibrated | Families 320–335 | Families 336–351 | Calibrated ordinary XY (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero floor effect | 0.90132 | 0.90132 | 0.95185 | 0.84777 | 12.927 |
| Kinematic turn | 0.92658 | 0.90231 | 0.95194 | 0.84979 | 13.112 |
| Direct regression | 0.93173 | **0.88738** | 0.93943 | 0.83209 | 12.880 |
| Frozen JEPA approximation | 0.90122 | 0.90111 | 0.95157 | 0.84765 | 12.905 |
| Full correction | 0.92311 | 0.89209 | 0.94341 | 0.83762 | 12.916 |
| Variance filter, rank 8 | 0.91360 | 0.89501 | 0.94723 | 0.83954 | 12.922 |
| Repeatable correction, rank 8 | 0.90381 | 0.89130 | 0.94160 | 0.83798 | 12.923 |
| Without the predictor term | 0.90374 | 0.89128 | 0.94161 | 0.83794 | 12.926 |

The first four numerical columns show 1,600 ms sensor RMSE in training standard deviations for the floor effect on a command switch. Block columns use calibrated forecasts. The direct switch estimator uses source histories and sensor labels. Ordinary XY for every method includes the same frozen JEPA forecast of continuing the prefix. The calibrated correction narrowly passes the ordinary XY guard against the **unscaled** approximation (12.922986 vs 12.923376 mm). The calibrated direct model remains ahead.

The correction's mean squared sensor error minus zero is −0.01795 [−0.03994, −0.00212]. Against direct prediction it is +0.00697 [+0.00323, +0.01117]. Against the same correction without the predictor term it is +0.000027 [−0.000068, +0.000122]. These are pointwise 95% intervals over 5,000 family resamples conditional on fitted rules. No adjustment covers the choice to examine calibration after the original failure. The 1,400 ms diagnostic still misses zero (0.42756 vs 0.42699).

## What was fitted

Each outer fold excludes the evaluated family block and load. Within the other 16 families, one half and one eligible load fit the unscaled rule. The other half and remaining load provide calibration forecasts. Exchanging both assignments gives four inner folds. The five previously trained JEPA exports stay fixed. Only the new rules respect these load exclusions.

Each method and seed receives one multiplier per outer fold. For predictions $p$ and targets $y$ at 1,600 ms, the multiplier equals the sum of products divided by the sum of squared predictions, clipped to [0,1] and set to zero when the denominator vanishes. The multiplier shrinks deviations from the fitting mean switch response on every channel, including XY. No target-pair prefix, observer packet or evaluation outcome enters calibration. The intervals, actions and original stopping rule stay in the record.

**Decision.** Stop this correction and retain calibrated direct regression as the comparison to beat. A useful next test would compare a floor-only fit with a model that also conditions on the body using identical calibration. A gain on the signed switch response can occur even if all loads receive the same forecast. Require an improvement in the difference between loads before attributing a gain to recombination.

## Independent calculation

Run `python sweep/check_switch_scale.py` from the repository root with the Python standard library. The checker validates the nested split, recomputes 240 multipliers from the [inner folds](../sweep/switch_scale/inner.csv), and reconstructs 40 seed scores and eight method summaries from [outer moments](../sweep/switch_scale/outer.csv). The per-family calculation uses $E[y^2] - 2aE[py] + a^2 E[p^2]$ for multiplier $a$. The outer moments are evaluator-only. This checks arithmetic on the recorded moments. The [full verification](switch.md#reproduction) regenerates them from the two sensor caches.

[Calibration code](../sweep/switch_scale.py) · [CSV checker](../sweep/check_switch_scale.py) · [Scores by seed](../sweep/switch_scale/scores.csv) · [Contrasts](../sweep/switch_scale/contrasts.csv) · [All sequences](../sweep/switch_scale/sequences.csv)
