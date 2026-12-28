# Can MicroDuck's joints identify the carried load?

28 December 2026 · [Protocol](body-sensors-design.md) · [Code](../sweep/body_sensors.py) · [All cutoffs](../sweep/body_sensors/summary.csv) · [Primary cases](../sweep/body_sensors/cases.csv)

**A single posture after 200 ms distinguished the three loads in 36/36 comparisons for command 5 and 32/36 for command 2.** Matching the full joint history gave 35/36 and 29/36. Replacing the reference command with the other one reduced the single-posture score to 12/36 in both directions. The robot's motion matters when interpreting this body signal. These tests use exposed trajectories and simple comparators. No JEPA was trained or evaluated.

## A separate rigid-floor reference

On the [guided fixtures](body-reference.md) an ideal vertical velocity helped compensate for load. Here we ask what the actual simulator sensor channels reveal. The evaluator compares 36 rigid-floor runs spanning three exposed reset seeds, three reference payloads, commands 5 and 2, and two integration steps. It checks the plate-contact boundary against a second surface without exposing that surface to the comparator. Command 5 never touches the test plate. All 18 command 2 trajectories first touch between 425 and 445 ms, recorded at the start of the flagged integration interval. Both commands have ordinary ground support before that boundary.

The primary comparison uses relative joint angles at 20 ms intervals from 20 through 200 ms. Each query is compared with three labelled payload templates at another seed and the opposite integration step, keeping the command fixed. This yields 36 scores per command from 18 trajectories used in both roles. Different starts change initial pose perturbations, settling and delay schedules together. Repeated comparisons are dependent. All figures below are descriptive.

## Matched commands

Every column below changes both the start and the integration step between templates and query. Recognition uses the nearest of the three labelled templates. The continuous estimate projects the query onto the line through 0 and 95 g without clipping, so it never uses the 35 g template. The equal-prior constant incurs 39.23 g RMSE across loads. The midpoint between the two anchors misses 35 g by 12.50 g.

| View | Correct, command 5 | Correct, command 2 | RMSE, 5 (g) | RMSE, 2 (g) | RMSE at 35 g, 5 / 2 (g) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Settled joints, before command | 23/36 | 23/36 | 39.97 | 39.97 | 37.01 / 37.01 |
| All ten joint samples | 35/36 | 29/36 | 12.04 | 16.51 | 12.48 / 16.98 |
| Last joint sample | 36/36 | 32/36 | 8.70 | 10.16 | 10.81 / 10.82 |
| Joint changes from first sample | 25/36 | 18/36 | 35.31 | 46.21 | 31.69 / 46.41 |
| Angular velocity history | 32/36 | 18/36 | 12.89 | 49.45 | 10.39 / 48.73 |
| Acceleration history | 17/36 | 19/36 | 37.04 | 46.78 | 34.47 / 39.85 |

The ten-sample recognition test clears one third in every query seed and both step directions, assessed separately. Its worst seed scores are 91.67% and 75.00%. Recognition on 35 g under command 2 is only 6/12. The projection misses the middle-load requirement for that command. The ten-sample comparison fails to beat the last sample for either command. Subtracting the first reading removes useful information or adds variation. No history benefit follows from this test.

- **Reset sensitivity.** Keeping the same seed across steps yields 18/18 for each command with the joint history. The seed fixes initial pose perturbations and motor delays. At different seeds but the same integration step the counts are 34/36 for 5 and 28/36 for 2. This makes shared resets a poor test of generalization.
- **Time sensitivity.** At 20, 100, 200, 400 and 2,400 ms, the full joint history produces 24, 24, 35, 36 and 35 correct out of 36 for command 5. For command 2 these counts are 24, 29, 29, 29 and 36. The last result for command 2 uses motion after contact. It cannot enter a pre-contact comparison. The 200 ms cutoff remains fixed.

## Can one command stand in for the other?

We specified this [follow-up](body-command-design.md) after seeing the matched results. Transfer the load templates from one command to the other. The translated version adds the unloaded difference between the two commands using a separate third seed. It therefore consumes two additional unloaded references. At 0 ms all controls give exactly the same predictions before command assignment (23/36). At 200 ms the raw single-posture rule always selects 95 g.

| Reference → query | Posture, raw → translated | History, raw → translated | Translated history RMSE, all / 35 g |
| --- | ---: | ---: | ---: |
| 5 → 2 | 12/36 → 32/36 | 12/36 → 32/36 | 14.81 / 15.20 g |
| 2 → 5 | 12/36 → 17/36 | 13/36 → 23/36 | 22.48 / 16.47 g |

In the second direction the translated last posture misses all 12 heavy-load cases. The response vectors between 0 and 95 g across commands have [cosines](../sweep/body_sensors/axes.csv) from 0.756 to 0.907 on the full joint history. Even with this directional agreement, neither translated view meets the middle-load error criterion in both directions. All primary and cross-command comparisons retain every case. There are no ties or collapsed directions in these comparisons. [Transfer code](../sweep/body_command.py) · [Full comparison](../sweep/body_sensors/command.csv)

The [next check](body-forecast.md) reverses this task and forecasts the second movement before any observation of the queried combination.

## Interpretation and next review

The study would only receive a fixed set of separate reference histories. The evaluator here has labelled templates. It is testing what a sensor signal could contain. It uses no held combination, learned weights, contact flags as inputs or target movement. The observation after settling is outside the [post-command input contract](../ADR/0018-isolate-source-inputs-and-audit-exposure.md). Keep it as a control. Any load signal here leaves open whether MicroDuck can predict the signed effect of an unseen support, and whether an exploratory reading can change a useful correction after cost.

**29 December review.** Retain a single command-matched posture and an unloaded offset as simple controls. A turn that misses the plate can carry substantial body information. In the decision study, separate information about initial conditions from information about the test material. **2 January 2027.** Require the simulator and references to qualify before collecting new study inputs. **5 January.** Compare simple posture and calibrated mechanical controls on the same permitted histories across independent launches. Require a reproducible signed floor effect and a repeatable command-specific interaction before a learned comparison. **12 January.** Review the forecast and decision evidence separately. The training hold remains.

## Reproduce

Run `bash sweep/verify_body_sensors.sh ../Demiurge/results/body` with the [pinned evaluator files](https://github.com/CLMNTGQ/Demiurge/tree/main/results/body). The script checks source digests and compares all four output tables byte for byte. Omit the argument for [offline tests](../sweep/test_body_sensors.py). No simulator imports, device data or robot release.
