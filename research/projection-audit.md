# Where does the forecast lose the effect of the floor?

21 December 2026 · Development 1A · [Design before scoring](https://github.com/CLMNTGQ/Physical-JEPA/commit/2a2b18ca45d496153be5f0ce57cb5297c3d013e1) · [Manifest](projection-manifest.json) · [Reproduce](../experiments/microduck/README.md#projection-audit) · [Earlier negative result](microduck-results.md)

**Both the target projection and the learned forecast attenuate the terminal response.** For all six commands with a measured effect, the RMS magnitude falls first when projecting the true future to 16 coordinates and again when predicting it from histories. The two commands with no response acquire a false predicted contrast. Improving the target alone may leave the forecast unreliable.

![Magnitude of the tile intervention over time and signed terminal errors for all eight commands](../results/microduck/projection.png)

## What changes in each comparison?

Each of 128 previously inspected development families contributes both material variants for every action. Use forward travel in the initial body frame on tile A minus travel on B, in mm. Both walks start from the same full state. The estimator receives histories on other load–surface pairs and no measurement on the target combination. Predictor calls are separate for the two worlds. The evaluator forms differences afterwards.

For each family, command and time let $y$ denote the signed measured difference, $r$ the difference reconstructed from the **true** standardized 208-dimensional trajectories through the training PCA, and $h$ the difference between decoded forecasts. The reconstruction has privileged access to the entire future. Only the trained width 16 has a forecast. Widths 1, 8, 32 and 208 check the representation. A reduction in RMS magnitude alone cannot establish that the signed effect is predictable.

$$
E[(h-y)^2] = E[(r-y)^2] + E[(h-r)^2] + 2 E[(r-y)(h-r)].
$$

The first residual measures projection error. The second measures the forecast error against the projected target after decoding to forward mm. The product matters because evaluation uses one physical coordinate. Full-vector orthogonality does not remove this term here. Compute errors within each fitted model and average scores over the five paired initializations. The family is the sampling unit. A mean forecast in the row file supports inspection only.

## Terminal results across the full menu

The first three columns after the command give RMS magnitudes. The remaining columns give signed-effect RMSE in mm. A zero-change forecast has RMSE equal to the measured RMS. The direct network predicts all trajectory channels from the same evidence. The ridge model uses flattened histories. Projected ridge sends its output through the same training basis as a control.

| Command | Measured | True PCA 16 | Forecast | Projection error | Within-basis error | Total error | Direct | Ridge | Projected ridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000 | 0.000 | 1.144 | 0.000 | 1.144 | 1.144 | 0.079 | 0.037 | 0.046 |
| 1 | 4.526 | 3.774 | 0.945 | 1.514 | 3.035 | 3.885 | 4.537 | 2.968 | 3.049 |
| 2 | 5.242 | 3.738 | 1.255 | 2.464 | 3.961 | 5.434 | 5.232 | 4.635 | 4.675 |
| 3 | 4.078 | 2.948 | 0.895 | 1.913 | 2.532 | 3.753 | 4.075 | 3.752 | 3.779 |
| 4 | 3.257 | 2.151 | 1.227 | 1.446 | 1.594 | 2.619 | 3.267 | 2.358 | 2.533 |
| 5 | 0.000 | 0.000 | 1.022 | 0.000 | 1.022 | 1.022 | 0.081 | 0.117 | 0.109 |
| 6 | 5.751 | 3.844 | 1.080 | 2.587 | 3.033 | 5.039 | 5.758 | 3.970 | 4.319 |
| 7 | 3.490 | 2.062 | 0.809 | 1.996 | 1.792 | 3.265 | 3.485 | 3.238 | 3.206 |

**Descriptive pooled check.** Averaging squared error equally over the eight commands and 128 families, taking the root within a fit and then averaging fits gives 3.608 mm for the forecast, 3.086 for ridge, 3.178 for projected ridge, 3.882 for direct and 3.881 for zero. Forecast minus ridge MSE is +3.495 mm² with a paired family standard error of 0.489 mm². The same contrast against projected ridge is +2.919 ± 0.435 mm². These post hoc summaries condition on the five existing fits and the inspected bank. They provide no independent confirmation.

## Why command 2 is informative

This command was inspected before the audit. It requests 0.28 m/s forward and −0.75 rad/s yaw for 1.6 s. At the endpoint the error components in mm² are **6.072** from projection, **15.696** against the projected target and **+7.759** from their interaction, yielding **29.528** after rounding the sum of unrounded values. Assigning percentages to two independent causes would be misleading. The five individual total RMSEs range from 5.395 to 5.487 mm.

| PCA width | Reconstructed RMS (mm) | Reconstruction RMSE (mm) | Correlation with measured effect |
| ---: | ---: | ---: | ---: |
| 1 | 0.254 | 5.125 | 0.456 |
| 8 | 2.224 | 4.254 | 0.594 |
| 16 | 3.738 | 2.464 | 0.900 |
| 32 | 4.121 | 1.933 | 0.940 |
| 208 | 5.242 | < 0.000001 | 1.000 |

The reconstructed terminal differences track variation between families. In a post hoc comparison each learned fit has **negative** correlation with the measured differences (−0.292 to −0.153). Projected ridge reaches +0.439. Increasing the amplitude of the learned contrast by a positive constant would preserve its correlation. There is a prediction problem beyond simple shrinkage. This finding cannot distinguish the history encoder, the prediction head and their training objective.

At 0.2 and 0.4 s command 2 has zero measured effect. Reconstructing the whole trajectory creates RMS differences of 0.271 and 0.231 mm at those times. The temporal basis mixes early and later samples. Reading these as early physical contact would be a mistake. Actions 0 and 5 have zero measured and reconstructed differences across every family, width and time.

## Decision and next falsifier

Keep the original [failed energy comparison](../AIDR/0013-keep-the-failed-primary-energy-comparison.md). In 2A test a **single change to the training target** at fixed width and capacity, preserving paired material responses on training families. Keep the same predictor and include both ridge variants. A better privileged reconstruction with unchanged or worse signed forecast error would reject this proposed remedy. Retain the ordinary trajectory safeguard and the zero-effect controls. Agree margins on development before any independent test. No new family, fit, hardware result or transfer to a planner is claimed here.

## Evidence

- [Projection rows](../results/microduck/projection_audit.csv) contain 128 families × 8 commands × 8 times × 5 widths. Blank forecasts denote untrained widths. [Per-fit differences](../results/microduck/projection_predictions.csv.gz) retain all five fits at width 16.
- [Every width and time](../results/microduck/projection_widths.csv) · [Each fit](../results/microduck/projection_fits.csv) · [Decomposition](../results/microduck/projection_errors.csv) · [Controls](../results/microduck/projection_controls.csv) · [Pooled terminal check](../results/microduck/projection_terminal.csv).
- The [scorer](../experiments/microduck/projection_audit.py) checks all 448 hashes, the frozen transform, the earlier time course and terminal comparisons. Maximum absolute full-rank error is below 0.000002 mm. A [second calculation](../experiments/microduck/projection_check.py) checks the released rounded rows independently of the models. Both scoring runs produced identical tables and plot on the recorded stack.
