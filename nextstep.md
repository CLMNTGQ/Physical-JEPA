# From predicting a floor change to deciding whether to probe

**22 December 2026 · Development audits completed · Confirmation inactive**

[Study 01 · Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/paper/main.pdf) tests the ability to predict a new combination of payload and floor without observing it. [Study 02 · Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf) tests whether the expected benefit of an exploratory maneuver justifies its price. Read in that order. Both use the same simulation grid. Each runs independently.

[Local design](sweep/DESIGN.md) · [Local replay and evidence](sweep/README.md) · [All 576 comparisons](sweep/results/joint.csv) · [ADR](ADR/README.md) · [AIDR](AIDR/README.md)

## Completed work

| Step | Evidence | Decision |
| --- | --- | --- |
| 0. Historical record | [Original forecast](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/results/microduck/paired.csv) and [prior decision studies](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/appendix.md) | Keep the 5% energy criterion, A1 draft primary and failed pilots. |
| 1A. Forecast audit | [True-future projection](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/projection-audit.md) | Both projection and prediction attenuate the floor response. |
| 1B. Correction window | [Extra 100 ms](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/correction_window.md) | Only 2/32 starts permit disjoint corrections. The fitted rule gains zero at that duration. |
| Shared sweep | [Physical controls](sweep/results/physical.csv) | Exact replay passes. Repeat variation does not erase every paired effect. Revealing the tile changes fixed-command success by at most 0.469 points on the goal-averaged grid. |
| 2A development | [Learned sensor JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/jepa-architecture.md) | The trained paired JEPA does not reliably beat zero change. Retain the direct endpoint control. The broader [2A protocol](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/2a-jepa-protocol.md) remains a proposal. |
| Decision diagnostic | [Net gain and regret](https://github.com/CLMNTGQ/probe-or-step/blob/main/sweep/results/summary.csv) | Even without a price, the arc loses to a fitted fixed command in every goal-averaged setting. No joint cell qualifies. |

## Review of the first coordinated cycle

[Original estimates and tasks](https://github.com/CLMNTGQ/Physical-JEPA/blob/cfdd6133a045cd4141b0e3ca77e0fb614377aaa9/nextstep.md) · [Crossing evidence](https://github.com/CLMNTGQ/Demiurge/blob/main/CROSSING.md) · [Forecast diagnosis](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/paired-replay.md) · [Decision diagnosis](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/decision_boundary.md)

The six shared banks, four common modules and five shared evidence tables match byte for byte. On Linux x86-64, Python 3.12.16 and NumPy 2.3.5, the two archives reproduced independently. The frozen JEPA replay used PyTorch 2.8.0 CPU. All families in the existing sweep were exposed previously.

| Question | Evidence | Decision |
| --- | --- | --- |
| Can the new plate serve as ground truth? | A single launch produced two loaded supports on all nine main crossings. With 2.5 vs 1.25 ms physics steps, terminal drift ranged from 12.99 to 24.29 mm. The tolerance was 5 mm. | Keep these traces for simulator diagnosis only. |
| Is forecast error just attenuation? | Across all 32 historical evaluation families, the JEPA misses even with answer-informed gains per command (3.983 mm vs 3.744 for unadjusted direct XY). The reader given the actual future reaches 4.036 mm. | Investigate target information and readout quality before increasing predictor capacity. |
| Can knowing the floor repay a fee? | At fixed historical arc and start, 88 of 46,080 dependent comparisons have nonempty disjoint success sets. Maximum mean value across 144 goal-averaged cells is 1.5625 points. | Preserve the negative result. Do not select goals after inspecting the grid. |

## Next independent tests

1. **Démiurge.** Localise lateral drift on rigid ground using snapshots before contact and at tick 50. The [matched-launch study](https://github.com/CLMNTGQ/Demiurge/blob/main/REFINEMENT.md) reduced drift on the original step pair but showed nonmonotone sensitivity. Keep the end-to-end rule.
2. **Physical-JEPA.** Compare matched readers on raw future sensors and frozen target codes on separate development families. Score repeatable signed effects across launches and ordinary trajectory error. Keep actual futures strictly inside the evaluator.
3. **Probe-or-Step.** The direct, pivot and wait prefixes contact the plate in the first second on one launch. Once the simulator passes, enumerate reachable corrections at the same start across both plates before fitting a rule. Require measurable packet value over the best free option, calibration around zero and improvement over a fitted uninterrupted command.

## What stays on hold

- **Forecast transfer.** The current exchange is simulator state conventions and evidence tables only. A predictive handoff would require both a separately demonstrated forecasting benefit and a decision that needs it. Never give a Study 01 predictor query-pair histories.
- **Confirmation.** Exclude all used families, settings chosen by inspection and pilot exposures. Establish independent splits, worthwhile margins and statistical power in a separate design before opening outcomes. No confirmation families have been assigned or reserved in this sweep.
- **Physical work.** Zero hardware trials. A later feasibility study could measure timing and repeatability. No powered robot comparison, second dynamics family, registration or submission is scheduled.

[Previous Study 01 plan](https://github.com/CLMNTGQ/Physical-JEPA/blob/6fb7d1cac38832045ac24f5a7b325fd9bdfb921b/nextstep.md) · [Previous Study 02 plan](https://github.com/CLMNTGQ/probe-or-step/blob/c84a85ab2effe4be432a15f3c1e5901ae7c41bec/nextstep.md)
