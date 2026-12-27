# Can the model predict how payload changes a switch?

27 December 2026 · [Development protocol](body-design.md) · [Code](../sweep/body.py) · [Scores](../sweep/body/scores.csv) · [Paired contrasts](../sweep/body/contrasts.csv)

**A load-dependent component repeats between launches. The incremental value of the body history remains uncertain.** Floor history alone improves the forecast of the surface effect over zero. Adding body history to direct regression reduces both errors slightly in each block. Both paired intervals include zero. The corrected JEPA still loses to direct regression on the surface effect. Its cross-load advantage over the floor-only rule changes sign between blocks.

The [friction audit](../sweep/MOTOR-AUDIT.md) limits these results to the historical simulation. The five exports stay frozen. These are exploratory checks on exposed families, with no transfer to a policy.

## Comparing the same fitted rule across loads

For each switch, take the ending sensor difference between switching and continuing the command. Then subtract the value on the candidate tile from the value on the reference tile. This signed floor effect is the first target. The second target subtracts the same effect at a reference load from the effect at a held load, at the same launch.

Each fold fits on 16 other families and two load values. One rule predicts each load separately in the unseen family block. Its parameters, including its calibration, stay fixed between queries. Only the evaluator compares the forecasts. A rule using only floor history predicts zero for the load difference. Changing folds between loads would permit spurious differences from changing the fitted rule. The two reference loads occurred in fitting families. Payload exclusion applies to the new fits, with the original training history of the frozen JEPA unchanged.

| Method | Floor effect | Load difference | Load difference, 320–335 | Load difference, 336–351 |
| --- | ---: | ---: | ---: | ---: |
| Zero | 0.90132 | 1.18553 | 1.24264 | 1.12551 |
| Floor only | 0.88960 | 1.18553 | 1.24264 | 1.12551 |
| Floor and body, direct | **0.88738** | **1.18308** | **1.24061** | 1.12260 |
| Frozen JEPA approximation | 0.90111 | 1.18556 | 1.24269 | 1.12554 |
| Corrected JEPA | 0.89130 | 1.18408 | 1.24337 | **1.12166** |
| Without the predictor term | 0.89128 | 1.18405 | 1.24331 | 1.12166 |

Values are sensor RMSE in training standard deviations at 1,600 ms, averaged over exports. The load metric gives equal weight to the two held-minus-reference comparisons. Each includes all 14 command switches, both launches and the reference tile paired with all 12 tiles. All 25 historical seed scores for the five unchanged methods and both block scores per seed reproduce within 1e-8.

## What is repeatable?

The [mean product](../sweep/body/launches.csv) of the signed load differences on two launches is 0.14761 [0.09675, 0.20699] in squared standardized units. It is positive in both blocks (0.12463 and 0.17059). This describes agreement on the simulated outcomes. It does not show how much of that agreement can be recovered from separate source histories.

| First method minus reference, MSE | Floor effect, 95% interval | Load difference, 95% interval |
| --- | ---: | ---: |
| Floor only minus zero | −0.02099 [−0.03969, −0.00724] | 0 by construction |
| Direct minus floor only | −0.00394 [−0.01077, +0.00274] | −0.00580 [−0.01395, +0.00300] |
| Corrected JEPA minus direct | +0.00697 [+0.00323, +0.01117] | +0.00237 [−0.00219, +0.00659] |
| Corrected JEPA minus no predictor | +0.000027 [−0.000068, +0.000122] | +0.000068 [−0.000010, +0.000147] |

Intervals are pointwise percentiles over 5,000 paired family resamples conditional on the fitted rules. The two blocks share the model selection history. Low sample size, shared simulation dynamics and exposure to previous scores limit interpretation.

**Decision.** Neither criterion in the [design](body-design.md) passes. Retain the floor-only comparison and the fixed-rule load contrast. Stop this correction. Before changing the representation, require the load contrast itself to reproduce across integration steps on a qualified simulator. Preserve the archive separately.

## Reproduction

Use the [existing switch environment and caches](switch.md#reproduction). From the root, run `bash sweep/verify_switch.sh --cache CONSTANT_DIR SWITCH_DIR` or `bash sweep/verify_switch.sh --assets ASSET_DIR`. The script verifies both caches, rebuilds the [nested calibration](switch-scale.md), then compares all five new tables byte for byte. The new floor-only rule uses the same inner splits and clipping. The unchanged multipliers are reconstructed from the archived inner moments, with no held scores used for fitting.

[Family errors by seed](../sweep/body/families.csv) · [Multipliers](../sweep/body/multipliers.csv) · [Explicit contrast and isolation tests](../sweep/test_body.py)
