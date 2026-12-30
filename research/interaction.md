# What can the robot know about a load–floor interaction?

27 December 2026 · [Protocol and post hoc extension](interaction-design.md) · [Code](../sweep/interaction.py) · [Scores](../sweep/interaction/summary.csv) · [Decision](../AIDR/0015-report-the-signed-material-intervention-alongside-ordinary-walking.md)

**Only a reader of the actual sensor trajectory from the same launch beats zero on the interaction.** The corresponding reader on the learned JEPA target fails before the predictor is involved. The source-only forecast also fails. This localizes a problem with the tested target and reader together. It leaves open what a different reader could recover.

These are exposed historical simulations. The [friction error](../sweep/MOTOR-AUDIT.md) and the absence of 50 Hz histories prevent using these scores to qualify the corrected crossing. No new neural model was trained.

## When are the source worlds indistinguishable?

The predictor receives a library of walks from other body–floor combinations. For each family and comparison, check exact equality of the two libraries for each load, using only samples up to a cutoff. If both loads have identical libraries across the two floors, any deterministic predictor with the same commands and weights must predict zero floor effect for both. On these cases its squared interaction error equals the squared true interaction. Setting every other error to zero gives the following lower bound on overall interaction RMSE.

| Historical source history | Equal libraries under both loads | RMSE lower bound (mm) |
| ---: | ---: | ---: |
| 400 ms | 352 / 352 | 3.843 |
| 800 ms | 297 / 352 | 2.772 |
| 1,000 ms | 99 / 352 | 0.664 |
| 1,400 ms | 0 / 352 | 0.000 |

The 352 comparisons reuse 32 families and 11 non-identical tile assignments. A zero bound means that this exact-equality check no longer proves a limit. It does not establish practical identifiability. At 1,000 ms the ties account for only 2.99% of squared interaction, despite occurring in 99 comparisons. These cutoffs truncate **source** walks. No target packet or Probe-or-Step observation enters prediction. [Every cutoff](../sweep/interaction/collisions.csv)

## Where does the interaction disappear?

Define d(m) as forward travel on tile 0 minus forward travel on a comparison tile with payload m. The interaction Γ is d(120 g) minus d(15 g), computed at 1,600 ms on each of eight constant commands. These historical tiles differ from the future fast and slow plates. This comparison uses two endpoint loads and 11 tile pairs. The [previous sensor study](body.md) used three payloads, the identical-tile control and command switches. Its metric and denominator differ.

| Readout input | Access | Signed effect RMSE (mm) | Γ RMSE (mm) | XY RMSE (mm) |
| --- | --- | ---: | ---: | ---: |
| Fitting mean by command | Source-independent | 4.268 | 3.843 | 9.682 |
| Actual future sensors, 160 coordinates | Evaluator | 2.274 | 2.975 | 4.726 |
| Random projection of actual future, 32 coordinates | Evaluator | 4.178 | 4.930 | 7.055 |
| EMA target on actual future, 32 coordinates | Evaluator | 4.557 | 5.235 | 7.597 |
| Predicted JEPA codes, 32 coordinates | Source only | 4.409 | 3.902 | 11.998 |
| Predicted codes with body edge masked | Source only | 4.433 | 3.843 | 12.919 |
| Predicted codes with floor edge masked | Source only | 4.268 | 3.843 | 12.431 |

On Γ, the raw reader minus zero has MSE difference −5.923 mm² [−9.467, −2.667]. The EMA target minus the equal-width random control has +3.095 mm² [+0.759, +5.328]. The forecast minus zero has +0.456 mm² [+0.126, +0.909]. These directions agree in both family blocks. Masking either source edge removes the predicted interaction. The intact model responds to both inputs, yet its interaction estimate increases error. [All paired contrasts](../sweep/interaction/contrasts.csv)

For each tile comparison, fit the ridge readers separately for each command on the other 16 families, excluding the four queried load–tile combinations. Both launches within each training family contribute. Read the true EMA codes and the forecasts through the same teacher-fitted reader. Each candidate prediction uses only its own source library. Query labels enter the evaluator after prediction. Pairing never provides an extra input. The original weights and normalizers remain those of the five historical exports. Exclusions apply to these new readers and cannot retroactively certify the original training split.

Reported RMSE takes the square root after pooling squared errors over families, launches, actions, comparisons and, where applicable, the five exports. XY averages the two coordinates. Intervals are pointwise 95% percentiles over 5,000 paired family resamples conditional on fitted rules. [Seed scores](../sweep/interaction/scores.csv) · [Family errors](../sweep/interaction/families.csv)

## Post hoc check on attenuation and launch dependence

The true interaction has RMS amplitude 3.843 mm. The target reader produces 4.626 mm and the forecast only 0.744 mm. The forecast's smaller error than the target reader therefore does not demonstrate a useful correction. Shrinking predictions toward zero can beat a poor reconstruction.

Pairing the raw reader with the other launch's interaction raises its RMSE from 2.975 to 4.846 mm. The MSE difference against zero becomes +8.709 mm² [+5.129, +13.022]. The raw reader's gain depends on seeing that particular outcome. Source-only predictions remain identical in this check. [Launch exchange and amplitude](../sweep/interaction/launch_check.csv)

## Corrected crossing remains on hold

The [pre-pilot checks](../sweep/pilot_contract.py) run against synthetic controls. They reject overlapping family or reset lineage, exposure of any of the four held pairs during fitting, a missing evaluation pair, incorrect source cadence and extra channels. The assembler selects only 18 permitted source histories and returns one sensor tensor. It assumes verified canonical identifiers, sensor content and manifest completeness. A shape check cannot certify the origin of a channel.

The downstream numerical check must first receive an independently verified simulator pass. On paired launches it takes the smaller of the two integration steps' average cross-launch products of Γ and subtracts the mean squared change in Γ across steps. A positive family-resampled lower limit would allow a source audit only. With no valid new labels there is no measured result for this screen. The thresholds for a useful model gain, ordinary trajectory tolerance and required family count remain open.

**Next decision.** After convergence, measure the repeatable part of the interaction on the corrected 50 Hz histories. Test a reader of the repeatable response across launches before spending training effort on a predictor. A policy additionally needs a reliable difference between corrections. Neither a floor label nor a common displacement proves that difference.

## Reproduce

From the repository root, use the [existing environment](../sweep/README.md) and run `bash sweep/verify_interaction.sh --cache CONSTANT_DIR` with the historical constant-command cache or `bash sweep/verify_interaction.sh --assets ASSET_DIR` to recreate it. The [tests](../sweep/test_pilot_contract.py) independently enumerate equal libraries, reconstruct the paired intervals and check one reader against augmented least squares. The runner verifies the checksums and compares all six tables byte for byte.
