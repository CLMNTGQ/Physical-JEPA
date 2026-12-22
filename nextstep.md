# From predicting a floor change to deciding whether to probe

**23 December 2026 · Development only · Confirmation inactive**

[Study 01 · Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/paper/main.pdf) tests the ability to predict a new combination of payload and floor without observing it. [Study 02 · Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf) tests whether the expected benefit of an exploratory maneuver justifies its price. Read in that order. Both use the same simulation grid. Each runs independently.

[Local design](sweep/DESIGN.md) · [Local replay and evidence](sweep/README.md) · [All 576 comparisons](sweep/results/joint.csv) · [ADR](ADR/README.md) · [AIDR](AIDR/README.md)

## Decision · Learn what a contact changes about the next action

A robot can recognize the floor and still choose the wrong correction. Our proposed test is to forecast how a contact changes the difference between two possible continuations. A model must distinguish a displacement common to all actions from a change that favors one action. We will also test whether its evidence survives a new launch and a change of integration step. This is an exploratory direction. No projection, metric or action subset replaces either study's original criteria.

| Project | Verified progress | Failure or limit |
| --- | --- | --- |
| [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/ACTION-DRIFT.md) | All 96 branches replayed in both orders. | The change between surfaces in the XY action difference has 7.336 mm RMS signal and 6.903 mm step sensitivity. One launch only. |
| [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/response.md) | The repeatable residual lowers latent RMSE by 6.98% over the frozen JEPA on the signed floor effect. | At 4.004 mm, it trails a variance filter at 3.990 and direct regression with the same kernel at 3.512. No claim of physical superiority. |
| [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/reveal.md) | Two well-chosen corrections can recover 320 of 329 extra successes after the arc when all outcomes are known. | The oracle's best five-goal mean gain is 2.8125 points. Nine rows need more than two corrections. Privileged partitions do not establish an observable signal. |

## Next experiments and decisions

Dates below are proposed review dates in Paris. No unattended jobs are scheduled. Work can proceed on separate diagnostics. A shared forecast experiment requires a validated simulator and an independently supported use for new information.

1. **24 December · Démiurge, reviewed by Probe-or-Step.** Reuse the six one-second states. Compare each action difference at the first new loaded support and at a common elapsed time. Apply the existing force rule, retain the original clock and count missing events or wrong-foot matches as failures. Deliver a paired timing and drift table. If the forward sign and magnitude check fails to improve, retire event timing as the simple explanation. Require an identified repair, the original independently settled 5 mm screen and replication on other development launches before releasing labels.
2. **26 December · Physical-JEPA, reviewed by Démiurge.** Specify the sensor coordinates and timing of a future observation after a common prefix and two suffixes. First check whether the archived sensor stream contains that observation. Current traces cover uninterrupted commands only. Build an estimator on eligible source families or record the data gap. Compare a repeatable latent correction to equal-rank variance, unfiltered correction, a direct sensor forecast, a simple physical predictor and zero change. Stop if it only wins inside its own embedding or degrades the original XY check. No target-pair walks at inference. Keep every seed and command.
3. **28 December · Probe-or-Step, reviewed by Physical-JEPA.** The first [packet comparison](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/packet.md) ran ahead of the proposed review. Stop nearest-neighbor retrieval. After the arc it rescued 76 failures but destroyed 82 successes. Review whether the switch itself is predictable, first for an unchanged motion and then a fallback. Keep a single pair per public context, prior-only and shuffled controls, fixed price comparisons and all harmful switches. The old 60 + 20 packet is invalid at tick 50. Any new coupled experiment must produce legal measurements by that earlier time.
4. **29 December · Director's review.** Reconcile the three outcomes using the same units and branch definitions. No transfer from the current eight constant forecasts to the 14 unrepresented command switches. If the numerical gate remains closed, keep simulator diagnosis and archive studies separate. If the signal is transferable but the decision value stays negligible, keep a prediction study only. No independent families are reserved.

## What led to this decision

[Matched-step replays](https://github.com/CLMNTGQ/Demiurge/blob/main/FORK-DRIFT.md) · [Linear reading of a second launch](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/readout.md) · [Shared shift and action gaps](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/action-contrasts.md) · [Tolerance sensitivity](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/radius_robustness.md)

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

## Tests proposed on 22 December · historical plan

1. **Démiurge.** Localise lateral drift on rigid ground using snapshots before contact and at tick 50. The [matched-launch study](https://github.com/CLMNTGQ/Demiurge/blob/main/REFINEMENT.md) reduced drift on the original step pair but showed nonmonotone sensitivity. Keep the end-to-end rule.
2. **Physical-JEPA.** Compare matched readers on raw future sensors and frozen target codes on separate development families. Score repeatable signed effects across launches and ordinary trajectory error. Keep actual futures strictly inside the evaluator.
3. **Probe-or-Step.** The direct, pivot and wait prefixes contact the plate in the first second on one launch. Once the simulator passes, enumerate reachable corrections at the same start across both plates before fitting a rule. Require measurable packet value over the best free option, calibration around zero and improvement over a fitted uninterrupted command.

## What stays on hold

- **Forecast transfer.** The current exchange is simulator state conventions and evidence tables only. A predictive handoff would require both a separately demonstrated forecasting benefit and a decision that needs it. Never give a Study 01 predictor query-pair histories.
- **Confirmation.** Exclude all used families, settings chosen by inspection and pilot exposures. Establish independent splits, worthwhile margins and statistical power in a separate design before opening outcomes. No confirmation families have been assigned or reserved in this sweep.
- **Physical work.** Zero hardware trials. A later feasibility study could measure timing and repeatability. No powered robot comparison, second dynamics family, registration or submission is scheduled.

[Previous Study 01 plan](https://github.com/CLMNTGQ/Physical-JEPA/blob/6fb7d1cac38832045ac24f5a7b325fd9bdfb921b/nextstep.md) · [Previous Study 02 plan](https://github.com/CLMNTGQ/probe-or-step/blob/c84a85ab2effe4be432a15f3c1e5901ae7c41bec/nextstep.md)
