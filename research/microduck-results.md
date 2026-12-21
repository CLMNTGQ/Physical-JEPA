# MicroDuck in MuJoCo · development record

21 December 2026 · [Manuscript](../paper/main.pdf) · [Design](microduck-design.md) · [Reproduce](../experiments/microduck/README.md) · [Previous manuscript](https://github.com/CLMNTGQ/Physical-JEPA/blob/e18ee348d34ad48054bff642b893f182b8f24f06/paper/main.pdf)

**Decision.** The sensor-weighted memory fails its primary criterion. Retain the new physical benchmark. Do not claim that sensor weighting discovers a more reliable path. The most informative failure is a discrepancy between predicting average gait and predicting the effect of changing one tile. For command 2, the simulator produces an RMS change of 5.242 mm at 1.6 s. The learned memory predicts 1.255 mm. Its error on signed changes is 5.434 mm. A matched ridge regressor gives 4.635 mm. An identical prediction on both worlds gives 5.242 mm.

## What was rerun

The entire active empirical suite is derived from the same 448 MuJoCo families. The table maps the scientific questions to new protocols. A row is a reformulation on a walking biped. It does not assert numerical replication of previous tasks. The simulator states and query outcomes are always physical integrations. Neural and linear predictions, scoring, sensor corruption, mixture weights and privileged substitutions are offline operations.

| Earlier question | Current evaluation | Results |
| --- | --- | --- |
| Mechanical pilots, scalar memory, two-plan choice | Walking with ballast, two or eight commands, five goals, comparison with direct costs | [Decisions](../results/microduck/decisions.csv) |
| Width, predictor update, forecast substitution and decoder transfer | Widths 1, 8, 16, 32, two horizons and three sensor or image contexts, with labels on other families | [Transfer](../results/microduck/transfer.csv) |
| Memory composition and relocation | Three, five and seven actual edges, known reading order, mask on the far-tile history | [Means](../results/microduck/mean.csv) · [Storage checks](../results/microduck/relocation.csv) |
| Evidence overlap and disagreement | Exact duplicate, repeat with new reset, partial overlap, disjoint paths. Exchange weights or rotate disagreement | [By fit](../results/microduck/scores.csv) |
| Observability and action limits | Paired worlds with exact history collisions, eight commands, contact checks and squared-error lower bounds | [Actions](../results/microduck/actions.csv) · [Bounds](../results/microduck/limits.csv) |
| P1b conditional contact transfer | Switch material between observed and queried walks with a specified probability, using both integrated branches | [Shift](../results/microduck/shift.csv) |
| Preload and contact threshold | Reassign commands at fixed budget. Count actual far-tile contacts and stratify first contact by time. No spring labels | [Exposure](../results/microduck/exposure.csv) · [Effects](../results/microduck/tile_effect.csv) |
| Reliability, calibration and sensor noise | Fixed commands, two weighting branches, six predictor variants, five paired fits, eight repeats of two noise processes | [Paired](../results/microduck/paired.csv) · [Intervals](../results/microduck/intervals.csv) · [Readouts](../results/microduck/readouts.csv) · [Risk](../results/microduck/risk.csv) |
| Simulator trace and visual check | Actual joint states, two color plates and 1,792 neutral grayscale observations from the observed walks | [Family hashes](../results/microduck/families.csv) · [Time course](../results/microduck/time_course.csv) |
| Connection with Probe-or-Step, added after scoring | Value of perfect binary tile information given the two outcome matrices, unchanged start and equal probabilities | [Summary](../results/microduck/information.csv) · [Family decisions](../results/microduck/information_families.csv) |

## Integrity and scope

The [design commit](https://github.com/CLMNTGQ/Physical-JEPA/commit/e45eb9625860bb5a719166362e72329df795638a) preceded generation. The first collection had a reference far tile with exactly the settings of tile A. It was stopped and discarded before fitting. The corrected reference uses a time constant of 18 ms and sliding friction 0.85. The launch surface still shares the settings of A. The missing combination is a load and a two-tile scene. Poses, contacts and physical parameters are withheld from the historical sensor inputs. The supervised training targets include pose. The grayscale images are a separate external-camera control.

All 448 family files pass the shape, pre-contact and twin equivalence tests. A clean replay reproduced all 70 branches of families 320, 0, 319 and 447 in that order. Reversing the target materials and repeating the branch yielded identical traces. Replacing the complete query bank with missing values left primary inputs unchanged. Recalculation from the unpacked frozen archive reproduced all 18 result tables and the time-course figure byte for byte on the same machine.

The three-path sensor gate wins against the command gate in one of five paired fits. The energy gain is −0.000007 with a descriptive 95% crossed interval of [−0.00129, 0.00171]. It wins against direct regression in four fits, gaining 0.003251 [−0.00094, 0.00712]. Neither comparison meets the required 5% advantage. Initializations share one training population. The other results are exploratory and reuse the development families. There is no claim of independent confirmation.

## Boundaries between the two projects

Keep separate evaluations. A future common package could expose the MJCF construction, actuator and controller reset, full-state branching, command scheduler, contact logger and replay tests. Version the physical configuration with the policy and assets. Each project should own its own seeds, admissible evidence, losses and acceptance tests. No changes were made to Probe-or-Step. The present implementation follows its simulator conventions and is self-contained with pinned upstream downloads.

The best command changes for at least one goal in 20 families. With only the tile identity hidden, the privileged value is 0.029 mm of avoided terminal distance on average. This quantity is specific to the five goals and omits the cost and state change of a real probe. It does not bound the value of learning an unknown pose, payload or other hidden variable. A useful cross-project experiment would compare the frozen first forecast, a matched wait and a paid contact in separate arms, using goals sensitive to surface response. Never pool zero-contact scores with acquired evidence.

**Follow-up.** The [1A audit](projection-audit.md) used the same families to isolate the projection error. On new development families, hold the paths, loss budget and split fixed and compare a contrast-sensitive target with raw prediction and matched linear controls. Stop if the signed effect error fails to improve without degrading full-trajectory forecasts. Do not use the target pair as an online calibration source.
