# Physical-JEPA

**Physical memory and action · Study 01 of 02**

[Next steps](nextstep.md) · [Architecture decisions](ADR/README.md) · [AI decisions](AIDR/README.md) · [Paper layout](paper/README.md) · [Study 02 · Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf)

This study predicts the first interaction on an unseen pair. The companion study asks when a fresh reading repays its cost. The numbers specify the reading order. Both studies remain independent simulations.

## Can a world model predict the effect of a floor change?

A loaded MicroDuck crosses a familiar floor for the first time with this payload. Can its earlier walks on other load–floor combinations predict what happens next? We ask the model for eight action-conditioned futures before it sees any transition on the target pair.

[Illustrated manuscript](paper/main.pdf) · [Results and migration record](research/microduck-results.md) · [Design before collection](research/microduck-design.md) · [Reproduce the study](experiments/microduck/README.md) · [All tables](results/microduck) · [Research plan](research/direction-a.md)

![MuJoCo replay of MicroDuck crossing two surfaces from the same state, with measured forward travel](paper/figures/microduck.jpg)

*Family 320, command 2. Both branches start from one full simulator state. Only the far tile changes. The first foot contact occurs in the 0.64–0.66 s window. The colors distinguish the material settings for readers. Neither is supplied to the forecaster.*

## What changed

All active empirical studies now use the same articulated MicroDuck in MuJoCo 3.10.0, with Pollen Robotics’ ground-contact model, the v10 velstand walking policy and BAM M6 actuators. The pipeline integrates 31,360 trajectories in 448 families. Of those families, 256 train the predictors, 64 support calibration or decoder fitting and 128 evaluate development performance. Each family supplies both floor conditions and all action branches. No robot hardware or untouched confirmation set is involved.

| Development measurement | Finding |
| --- | --- |
| Planar trajectory error per coordinate | 5.21 mm for the sensor-weighted memory, 5.42 mm for the action mean |
| Primary energy comparison | Effectively tied with command-based weighting. The gain over direct prediction is 0.44%. Both miss the 5% criterion. |
| RMS change in forward travel at 1.6 s for command 2 | Measured 5.24 mm, predicted 1.26 mm |
| Error predicting that signed change | 5.43 mm for the memory, 4.63 mm for ridge, 5.24 mm for zero change |
| Value of learning only the tile identity with both outcomes known | 0.029 mm of mean goal distance avoided across five goals. A change of best command occurs for at least one goal in 20 of 128 families. |

**The main comparison fails.** Ordinary walking trajectories are easier to forecast than the difference caused by the new floor. The [1A audit](research/projection-audit.md) separates the effect of target projection from the error of forecasting that target. The two stages both attenuate the terminal response. Across the eight commands a linear forecast passed through the same basis still has a smaller error than the learned model. [Signed rows](results/microduck/projection_audit.csv) · [Manifest](research/projection-manifest.json)

![Three observed MicroDuck walks and one held-out walk](paper/figures/histories.jpg)

## How this relates to Probe-or-Step

Use compatible physical settings and share a tested simulator interface. Physical-JEPA receives zero observations on the target combination. [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step) evaluates the benefit of acquiring a new observation at a cost. Mixing these inputs would invalidate the first comparison. The present analysis measures an idealized information value. No paid probe is evaluated here. The repositories remain independent.

## Reproduction and history

The [active workflow](experiments/microduck/reproduce.sh) generates the data, checks deterministic replay, renders observations, fits 30 networks and regenerates the 18 CSV tables. See the [installation and frozen replay instructions](experiments/microduck/README.md). Historical experiment entry points remain available for auditing. The [previous project state](https://github.com/CLMNTGQ/Physical-JEPA/tree/e18ee348d34ad48054bff642b893f182b8f24f06) preserves the previous paper, proofs, configurations, code and negative results. Grasping, sliding objects, prescribed stance and spring experiments have been reformulated around walking where appropriate. Their original numbers apply only to the original tasks.

MicroDuck meshes © [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl), unmodified. MicroDuck renderings are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The scene, camera, material colors and annotations are project additions.
