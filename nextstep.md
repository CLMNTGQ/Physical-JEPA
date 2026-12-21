# From predicting a step to deciding whether to probe

**21 December 2026 · Joint development plan · 0, 1A and 1B complete**

Study 01, [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/paper/main.pdf), estimates what a loaded MicroDuck would do before seeing this load and floor together. Study 02, [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf), asks whether buying a reading or changing the first movement improves the decision after costs. Read in that order. The two feasibility studies have run independently. Keep the forecast interface on hold until both tasks justify it.

[Local architecture decisions](ADR/README.md) · [Local AI decisions](AIDR/README.md) · [Companion plan](https://github.com/CLMNTGQ/probe-or-step/blob/main/nextstep.md)

## Start here

[1A · signed effect audit](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/projection-audit.md) · [1B · correction windows](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/correction_window.md)

**1A.** The 16-component projection reduces the terminal response on all six responsive actions. Even after projection a linear predictor achieves 3.178 mm across the eight commands versus 3.608 mm for the learned forecast. For 2A review one change to the training basis at fixed capacity, with signed error, zero-response controls and ordinary trajectories checked together.

**1B.** Extending the last command by 100 ms creates disjoint corrections on only two of 32 walking starts. With waiting available, the paired planner switches to a probe on one start on the coarse grid and two on the fine grid. The four-neighbor rule gains zero at that duration and its overall net score falls on both grids. Retain the original deadline as a control. Prioritize a fixed-motion reading purchase under A1 in 2B. Keep movement selection on hold.

No new test population has been opened or assigned. The two projects use the same robot assets and policy, with different scenes, observations, command schedules and outcome definitions. The remaining steps are proposals.

| Prior evidence | Implication for the next run |
| --- | --- |
| [Physical-JEPA development](https://github.com/CLMNTGQ/Physical-JEPA/blob/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35/research/microduck-results.md) used 448 families. For command 2 the measured RMS change is 5.242 mm and the predicted RMS change is 1.255 mm. Error on the signed change is 5.434 mm, above ridge at 4.635 mm. | Audit what the projection retains before changing the encoder. Separate effect magnitude, signed prediction error and ordinary trajectory error. |
| [Perfect information on these five goals](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/results/microduck/information.csv) changes at least one best action in 20 of 128 families. The mean avoided distance is 0.029 mm with both outcome matrices given. | These goals offer little value for identifying only the tile. This estimate excludes motion and time. Never use it as an observed probe benefit. |
| [Probe-or-Step calibration](https://github.com/CLMNTGQ/probe-or-step/blob/4a4796e710e795c8fb3599c0a7a5bb3cfc6e6acb/revision/CALIBRATION.md) found 0/32 walking switches on each grid. Pushing had 88/256 and 91/256 switches. Both tasks missed the full screen. | First check whether both worlds admit a correction and need different ones. A good sensor cannot recover an infeasible continuation. Preserve the two-task failures. |

## Order and dependencies

| Work | Owner | Starts after | Output to review | Decision |
| --- | --- | --- | --- | --- |
| 0. Complete | Both | Existing archives | [1A manifest](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/projection-manifest.json) · [1B manifest](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/correction_manifest.json) | Replayed 18 tables and a figure for 1A and five reference files for 1B |
| 1A. Complete | Physical-JEPA | 0 | [1A · signed effect audit](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/projection-audit.md) | Test one target change with projected ridge as a control |
| 1B. Complete | Probe-or-Step | 0 | [1B · correction windows](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/correction_window.md) | Two rare opportunities, no public gain at the longer duration. Keep A1 |
| 2A. Test a targeted predictor | Physical-JEPA | 1A | Paired forecast report and frozen baseline | Promote only a replicable predictive gain |
| 2B. Isolate the value of the reading | Probe-or-Step | 1B | Matched access and cost curves | Distinguish correction from motion selection |
| 3. Exchange forecasts | Both | 2A and 2B | Versioned interface and replay tests | Reject leakage, unit errors and unsupported actions |
| 4. Test selective probing | Probe-or-Step | 3 | Decision comparisons with both policies frozen | Separate forecast gains from actual utility |
| 5. Decide on confirmation | Both | 4 or an independently viable study | One scoped claim, power calculation and protocol for review | Keep development and confirmation separate |

## Protocols for the completed steps

### 0 · Reproduce before extending

1. Save code revisions, package versions, MJCF and actuator sources, controller digest, time steps, observations, sample units and reset rules in a manifest for each project. Compare the floors and commands explicitly. A shared robot does not make the tasks interchangeable.
2. Follow the [Physical-JEPA replay instructions](https://github.com/CLMNTGQ/Physical-JEPA/tree/main/experiments/microduck) and run `bash experiments/microduck/reproduce.sh score` after unpacking the frozen data. Compare all 18 tables, including the 448 family hashes. Retain the five paired fits.
3. In Probe-or-Step, run `bash revision/calibration_verify.sh /tmp/calibration-replay` in a fresh output directory with the [numerical dependencies](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/window_requirements.txt). Check both grid resolutions, per-start decisions and the failed comparisons.
4. Cross-check [seed exclusions](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/SEEDS.md) against the Physical-JEPA family IDs, reset generator, preflights and fitting seeds. Mark every exposed family as development only. Store the two manifests and differences with the study that generated them. A replay verifies execution on this stack. Independent replication needs fresh evidence.

### 1A · Locate the physical information loss

Use the existing development families and the unchanged training transforms. For each tile pair and command compute the true signed change in forward travel, A minus B. Save three estimates separately.

- Project each **true** future through the fixed target basis and reconstruct it. This diagnostic is privileged. Report the error already present without a predictor.
- Decode the predicted embedding from the same histories. Compare it with the projected truth to measure prediction error within the learned subspace.
- Compare with direct trace prediction, matched ridge and a zero-change rule. Use one world per call and pair only after both predictions are saved.

Produce `results/microduck/projection_audit.csv` with family, action, horizon, width, truth, reconstruction, prediction and signed errors in mm. Summarize all eight commands at 0.2 s intervals, with widths 1, 8, 16, 32 and a full-rank identity check. Keep command 2 descriptive because it was inspected. Verify that actions 0 and 5 retain zero measured effect on this bank. Decompose squared errors with the cross term. Large errors after perfect reconstruction point to the predictor or readout. Loss in the privileged reconstruction motivates a target change.

### 1B · Check whether a better observation can change the move

For each starting state and proposed first movement, enumerate the successful suffix sets under each hidden response. Mark starts with an empty set, a common successful suffix or two nonempty disjoint sets. Report position, heading and uprightness failures separately while keeping the original joint criterion. Count all starts.

Retain the original deadline, command grids, target, sensor quality and price as controls. For a prospective development comparison vary only the remaining correction time. Define the alternative from the duration of a feasible corrective command before simulation. Compare direct action, equal-time waiting and a signed probe. Preserve pushing as a separate transfer control. Record planned and realized command duration and saturation.

Deliver `revision/correction_window.md` and per-start masks. Report how often the best movement changes when the planner gains permission to use a future packet, including the perfect-reading ceiling. If no such choice exists or even perfect sensing cannot cover the fee, close this movement design. A fixed-motion purchase study can still stand alone.

## Next experiments for review

### 2A · Implement and test a genuine action-conditioned JEPA

**Mandatory protocol:** [2A · Genuine Physical-JEPA](research/2a-jepa-protocol.md). The existing fixed-PCA predictor is a historical baseline, not a JEPA: it has no EMA target encoder and no latent JEPA objective. Do not report it as one.

Implement the target encoder, EMA update, action-conditioned latent predictor and stop-gradient latent prediction objective specified in the 2A protocol. First pass the architecture and leakage tests; only then run development training. The learned target representation may include a response-preserving training term, with an otherwise identical JEPA ablation. Keep target-pair outcomes out of inference. Compare with the fixed-PCA baseline, direct predictor and ridge under matched evidence and budgets.

Keep a new family split, common actions, effort per fit and at least five paired initializations. A proposed primary diagnostic is RMSE on signed terminal effects over a fixed set of commands. Report all-action energy, raw trajectory RMSE, interval coverage and per-command failures alongside it. Determine the minimum useful improvement and tolerable trajectory loss on development before collecting an independent check. Compare against both the existing model and the strongest simple predictor chosen on development. Resample whole families and paired fits. Stop if the lower gain bound misses the agreed margin or an ordinary-trajectory safeguard fails. The earlier failed 5% energy criterion stays in the record.

### 2B · Value a reading before valuing a movement

Preserve [A1](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/A1.md) as the current draft primary. At a fixed motion compare its prior-dependent purchase threshold with the separately calibrated price-only threshold. Keep the trajectory, reader, decoder and information budget matched. Score success minus the price actually paid. Integrate the prior and cost as specified by A1. Keep no-signal and perfect-signal controls and the original two tasks.

For the separate movement diagnostic compare the same chosen movement with its packet visible, masked and shuffled within a compatible condition. Hold the movement charge fixed for the information contrast. Compare with direct control using its normal feedback. Publish the fraction that change continuation, errors rescued or introduced, price curve and net gain in `revision/reading_value.md`. A benefit only after the same motion supports using the reading. It leaves the choice of movement open.

### 3 · Specify the handoff before sharing code

The proposed boundary is a versioned forecast from Physical-JEPA to a separate planner. Put one schema and example in the producer and a fixture with the same digest in the consumer. No shared package is required to test the contract.

| Field group | Required meaning |
| --- | --- |
| Identity | Schema version, simulator and policy digests, model revision, task and command catalogue version. Evaluator-only family identifiers stay outside the features. |
| Inputs | Ordered historical pair roles, admissible sensor channels and timestamps, feasible commands and horizons. State units, frame, actuator delay and observation cutoff explicitly. |
| Forecast | Joint draws with a shared draw index across actions, pose and observation channels, scale and calibration provenance. Include a conditional forecast of the future packet and its compatible suffix outcomes before using it for lookahead. |
| Evaluation only | Actual branch outcomes, latent tile, contact flags, sibling world, success masks and oracle choices. Never serialize them into planner input. |

Replay one no-contact case, one contact case and one incompatible action set. Test determinism, coordinate conversion, observation masking and the order of the branches. Removing all query labels must leave the forecast unchanged. Do not equate 1.6 s open-loop trajectories with conditional multi-command branches. If the consumer needs an unsupported horizon or gesture, extend and revalidate the predictor before transfer. Version the common simulator only after equivalent configurations replay within recorded numerical tolerances.

### 4 · Attribute the value of a probe

On separate development families use a paired design. Cross the movement selector with the continuation policy so that a better suffix cannot masquerade as better exploration. Compare direct adaptive control, a matched wait, the strongest fixed signed probe, always and never buy, a local Bayesian filter, a calibrated nearest-neighbour rule, the proposed rollout and its no-rollout ablation. Report any privileged oracle separately.

Log the decision before movement, the acquired packet, its cost, the realized post-movement state, suffix and outcome. Estimate three effects independently. The access contrast changes only the packet, the movement contrast holds the reader fixed, and net policy value includes all elapsed time and costs exactly once. Repeat on the finer action grid and with interpolation. A reversal under refinement triggers a numerical audit. A gain limited to a better continuation does not establish selective probing. Never pool success points with millimetres.

### 5 · Decide what deserves confirmation

Keep any useful prediction result independently reportable even if movement work stops. Before a confirmatory run select one claim, strongest comparator, estimand, margin, uncertainty procedure and stopping rule. Estimate independent-family requirements from a prospective development rehearsal, including variation across fits. Target at least 80% power. Reserve untouched seeds only after the design is reviewed. Preserve failed arms, document deviations and keep all already exposed data in development. Approval of a new primary, a freeze, an external registration, hardware work or submission remains separate.

For every accepted change add a numbered record in the owning register with the protocol, evidence and consequences. Update the two papers together only when their shared interface or interpretation changes. The first paper owns predictive fidelity. The second owns net decision value.
