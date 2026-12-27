# Physical-JEPA

**[Read the paper (PDF)](paper/main.pdf) · Study 01 · Can a World Model Predict the Effect of a Floor Change?**

Can a robot predict its first loaded crossing of a new floor from walks on other load–floor pairs, **without observing the target pair**?

We trained an [action-conditioned JEPA](research/jepa-architecture.md) to predict future inertial and joint embeddings for eight commands. A moving-average target encoder provides the training signal. A separate linear reader converts predicted embeddings to terminal position.

**Simulation limitation.** The [motor audit](sweep/MOTOR-AUDIT.md) found a friction indexing error in the original dynamics. All 16 sampled trajectories changed under the corrected lookup. The scores below describe the historical version only.

## Which evidence survives a new launch? · 27 December 2026

The [load interaction check](research/interaction.md) compares the same four historical combinations with one reader per command. The reader on actual future sensors achieves 2.975 mm error on the same launch and 4.846 mm on the other launch. Zero interaction scores 3.843 mm. The true-future JEPA target reader scores 5.235 mm and the source-only forecast 3.902 mm. The [corrected crossing contract](sweep/pilot_contract.py) has passed synthetic controls only. New training stays on hold.

## Predicting the effect of payload · 27 December 2026

**The simulated load effect repeats across launches.** The [fixed-rule comparison](research/body.md) asks whether source histories predict that effect. At 1,600 ms, the load-difference error is 1.18553 with floor history alone, 1.18308 with body and floor histories and 1.18408 with the corrected JEPA. Uncertainty includes zero gain from adding the body history. The learned predictor has no established advantage. Keep the historical bank separate until the [simulator checks](https://github.com/CLMNTGQ/Demiurge/blob/main/APPROACH.md) pass.

## Command switches · 26 December 2026

**All 14 historical switches now have verified sensor observations.** We tested whether a correction to five frozen JEPA models predicts how a change of floor affects a turn. At 1,600 ms, the corrected sensor error is **0.90381** against **0.90132** for zero floor effect, in training standard deviations. The model improves the XY switch effect over zero (3.369 vs 3.503 mm), but ordinary XY error rises from 12.923 to 12.971 mm against the frozen approximation.

**Post hoc calibration.** Shrinking each forecast toward the fitting mean improves the corrected model to **0.89130**. [Calibrated direct regression](research/switch-scale.md) reaches **0.88738** and wins on both family blocks. Removing the JEPA predictor term while keeping the target encoder yields **0.89128**.

**Decision.** Stop this correction. The 32 families are development data. The adapter assumes a 1,200 ms prefix and a 400 ms continuation. No policy received its forecasts. The linked paper covers the earlier benchmark.

[Results and limitations](research/switch.md) · [Design](research/switch-design.md) · [Scores](sweep/switch/summary.csv) · [Replay](sweep/verify_switch.sh)

## Constant commands · 23 December 2026

**Verified progress.** A small correction predicts the part of the JEPA's error that repeats across starts. With the neural weights frozen, latent floor-effect RMSE falls from **0.26896 to 0.25020**. Forward-effect error falls from **4.150 to 4.004 mm**. Inference still sees only other load–floor combinations.

**Failure and limitation.** A same-rank variance filter scores **3.990 mm** and a direct supervised fit with the same input kernel scores **3.512 mm**. Better latent prediction alone would pick the wrong method for forward travel. These results reuse 32 development families. There is no independent confirmation.

[Method, all controls and limitations](research/response.md) · [Does the floor change which action works?](research/action-contrasts.md) · [True-future diagnostics](research/readout.md) · [Replay](sweep/verify_response.sh) · [Plan](nextstep.md)

## Original benchmark

**Result in MuJoCo.** Across 36 load and floor settings, the paired JEPA’s error on the signed change in forward travel is **4.15 mm**, against 4.13 for zero change, 3.98 for ridge and 3.74 for direct endpoint prediction. None of its five point wins over zero survives the simultaneous comparison. All evidence is from development simulation.

[Run the trained JEPA](sweep/README.md) · [Weights](sweep/weights) · [Effect map](paper/figures/effect.pdf) · [All scores](sweep/results/summary.csv)

![MicroDuck in MuJoCo. Three observed walks show the robot loaded on floor R, empty on R and empty on B. The loaded walk on B is held out for scoring.](paper/figures/histories.jpg)

**Original primary test.** The earlier [sensor-weighted PCA forecaster](experiments/microduck/train.py) gained **0.44%** over direct prediction and essentially zero over command-only weighting. It missed the prespecified **5%** criterion against both controls. On command 2 it predicted a 1.26 mm RMS effect against 5.24 mm measured, with 5.43 mm error. [Original results](research/microduck-results.md) · [Projection audit](research/projection-audit.md)

**[Study 02 · Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step)** asks whether paying for a new observation improves a decision on the same simulated starts. Its policy does not use a JEPA forecast. [Read the paper (PDF)](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf)

**[22 December · Development audit](research/paired-replay.md)** — All 18,432 replays matched the archived endpoints, minimum alignment and first-contact tick. Even using the actual future, the target encoder and its reader give **4.036 mm** signed-effect error. Optimistically rescaling the ordinary JEPA by command gives 3.983 mm. Both remain above 3.744 mm for direct XY.

**[Démiurge](https://github.com/CLMNTGQ/Demiurge)** has completed its [first articulated crossing](https://github.com/CLMNTGQ/Demiurge/blob/main/CROSSING.md). The simulator reproduces fixed-step runs but fails its 5 mm terminal drift criterion. All study scores here still use the original two-tile setup. No new plate trajectories enter these models.

[Paper source](paper/main.tex) · [Original replay](experiments/microduck/README.md) · [Next steps](nextstep.md)

<details>
<summary>Research notes and credits</summary>

[Experimental design](research/microduck-design.md) · [Architecture decisions](ADR/README.md) · [AI decisions](AIDR/README.md) · [Earlier project overview](https://github.com/CLMNTGQ/Physical-JEPA/blob/ede327b3a2ec01cdbf9316c8b5d689d9e1cd21a9/README.md)

MicroDuck meshes © [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl), unmodified. MuJoCo renderings under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

</details>
