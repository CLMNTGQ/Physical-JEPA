# Can MicroDuck predict what changes after a turn?

26 December 2026 · Study 01 · Development simulation

**Simulation limitation.** The [motor audit](../sweep/MOTOR-AUDIT.md) found a friction indexing error in the original dynamics. All 16 sampled trajectories changed under the corrected lookup. The scores below describe the historical version only.

[Replay design](switch-replay-design.md) · [Forecast design](switch-design.md) · [Historical stop](../docs/decision-history.md#stopped-low-rank-correction) · [All scores](../sweep/switch/summary.csv)

**Stop the current correction.** It predicts part of the change in terminal position when the robot switches commands. At 1,600 ms its sensor error is 0.90381, against 0.90132 for predicting that the floor has no effect on the switch. Ordinary position error also increases. Both requirements were set before this scoring run in the recovered development design. It was local, with no external preregistration.

## What was measured

Imagine walking straight for 1,200 ms and then turning for 400 ms. On each floor we subtract the result of continuing straight from the result of turning. We ask how much that difference changes between floors A and B. The robot must forecast each candidate before moving, with access to one library of walks from other load–floor combinations.

For prefix $a$, suffix $b$ and observation $s$ the evaluation target is

$$
(s^A_{a,b}-s^A_{a,a})-(s^B_{a,b}-s^B_{a,a}).
$$

The observation at 1,600 ms includes three gyroscope channels, three accelerometer channels and fourteen relative joint positions. Sensor errors use the respective training standard deviations. The earlier reading at 1,400 ms serves as a diagnostic. Both position columns report RMSE per coordinate in mm. The switch effect uses all 14 changes. Ordinary position uses all 16 sequences with equal weight on A and B, including the A/A control.

| Forecast | Sensors at 1,600 ms | Sensors at 1,400 ms | XY switch effect (mm) | Ordinary XY (mm) |
| --- | ---: | ---: | ---: | ---: |
| Zero floor effect | 0.90132 | 0.42699 | 3.503 | 12.927 |
| Kinematic turn | 0.92658 | 0.47953 | 10.273 | 28.186 |
| Direct regression | 0.93173 | 0.45858 | 3.555 | 12.932 |
| Frozen JEPA approximation | 0.90122 | 0.42707 | 3.502 | 12.923 |
| Full correction | 0.92311 | 0.45366 | 3.420 | 12.964 |
| Variance filter, rank 8 | 0.91360 | 0.43791 | 3.362 | 12.955 |
| **Repeatable correction, rank 8** | **0.90381** | **0.43778** | **3.369** | **12.971** |
| Same correction without the predictor term | 0.90374 | 0.43771 | 3.366 | 12.972 |

Each entry averages five per-export roots. The direct, kinematic and zero switch effects are deterministic and repeat across exports. All ordinary position estimates start from the same frozen uninterrupted forecast for that export. The zero control retains the mean switch response fitted on other families. Only its difference across floors is zero.

## What the controls establish

- **Sensor prediction fails the screen.** Against zero, the correction loses on families 320–335 (0.95979 vs 0.95185) and wins on 336–351 (0.84411 vs 0.84777). The pooled difference in mean squared error, correction minus zero, is +0.00454 with a pointwise 95% interval of [−0.02307, +0.02596]. The data leave the direction uncertain. Against equal-rank variance the difference is −0.01779 [−0.03174, −0.00620].
- **The XY result is mixed.** The switch-effect MSE falls by 0.919 mm² versus zero, but variance achieves slightly lower point error. Ordinary XY MSE rises by 1.227 mm² [0.343, 2.248] against the frozen approximation. Dropping the predictor term retains the teacher and linear readers and gives almost identical sensor error. A low-rank map on source histories could explain the effect.
- **A positive repeatability measure leaves a prediction problem.** The observed sensor contrast at 1,600 ms has mean square 0.81237. Its cross-product between launches is 0.19235. This estimates repeatable power only under conditional independence and equal conditional means. It gives no guarantee that the available sources reveal the effect.
- **Post hoc arithmetic check.** A separate loop recomputed sensor and XY errors from the raw arrays for every family, sequence, method and seed. The improvement in MSE over zero is twice the mean forecast–target product minus the forecast mean square. At 1,600 ms this is 0.147878 − 0.152420 = −0.004542. Positive alignment alone did not offset the size of the predicted changes.

[Five exports](../sweep/switch/scores.csv) · [All sequences](../sweep/switch/sequences.csv) · [Fitted ranks](../sweep/switch/ranks.csv) · [MSE comparisons](../sweep/switch/contrasts.csv) · [Launch comparison](../sweep/switch/repeatability.csv) · [Audit](../sweep/switch/audit.csv)

The intervals use 5,000 paired family resamples after averaging squared errors over seeds. They condition on fitted rules, omit refitting uncertainty and have no multiplicity correction. Blocks exchange roles in the fits. All 32 families were exposed previously. The original primary criterion remains unchanged.

## Coverage and limits

The [replay manifest](../sweep/switch_replay/manifest.csv) covers 2,304 starts, 4,608 prefixes and 36,864 branches, including 32,256 switches. The historical replay checked each prefix against constant trajectories and the stored packet. It matched endpoint XY and minimum trunk alignment at float32 precision. The 26 December run verified all 32 cached families against their digests and freshly reproduced the first and last families in reverse order. The nominal times use the archived 20 ms clock. MuJoCo derived IMU and position values can precede stored joint positions by one 5 ms integration step.

Five frozen [JEPA exports](jepa-architecture.md) provide constant-action predictions and moving-average target encoders. The switch approximation uses one quarter of the difference between two constant-action codes. The fitted correction uses the actual switched codes only on other families and other loads. Each fold fits 16 families × 2 loads × 12 tiles with both starts. The original neural weights predate this exclusion. The forecast sees no target-pair prefix, other candidate's prediction, family identifier or evaluator state. There was no neural optimization.

The **adapter** now covers the 14 historical switches and two continuations. The frozen predictor itself still maps to eight constant actions. The evaluation uses 60 + 20 ticks. Probe-or-Step would need outcome forecasts for a specific goal and a legal observation at its own decision time. These sensor differences supply neither a calibrated joint success distribution nor evidence of paid information value. No 50 + 70 timing, Démiurge plates or hardware were tested.

**Follow-up, post hoc.** In a [separate nested calibration test](switch-scale.md), a fitted multiplier reduces the corrected model's sensor error to 0.89130. Calibrated direct regression reaches 0.88738, and omitting the JEPA predictor term yields 0.89128. The original decision stands.

## Reproduction

Use the [CPU dependencies and pinned assets](../experiments/microduck/README.md). The verified cache run used Python 3.12.16, NumPy 2.3.5 and PyTorch 2.8.0 CPU. The reverse-order replays used MuJoCo 3.10.0 and ONNX Runtime 1.23.2. The verification script checks the original five exports and the seven unscaled tables and the nine calibration tables. It accepts directories of previously verified arrays, one file named by family per directory.

```bash
bash sweep/verify_switch.sh --cache "$CONSTANT_DIR" "$SWITCH_DIR"
```

To reconstruct both caches from pinned simulator inputs on a fresh machine, run the following from the repository root. This longer route recomputes all 32 families. Only the cache route and the two reverse-order boundary replays were repeated on 26 December.

```bash
bash experiments/microduck/fetch.sh .physical-jepa-cache/assets
bash sweep/verify_switch.sh --assets .physical-jepa-cache/assets
```

[Replay code](../sweep/switch_replay.py) · [Forecast](../sweep/switch_forecast.py) · [Secondary arithmetic check](../sweep/audit_switch.py) · [Tests](../sweep/test_switch_forecast.py) · [Checksums](../sweep/SHA256SUMS)
