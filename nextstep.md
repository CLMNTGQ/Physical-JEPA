# From predicting a floor change to deciding whether to probe

**21 December 2026 · Development benchmark completed · Confirmation inactive**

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

## Next work within one research week

No new outcomes are needed for these proposed independent checks. The time allocations are estimates for one researcher.

1. **Independent reproduction, 2 h.** Use clean checkouts and the recorded Python environment. Run `bash sweep/verify.sh` in each and `bash sweep/verify.sh --network` in Physical-JEPA. Compare the six common banks and shared CSVs byte for byte. Record platform, dependency versions and any differences before interpreting them.
2. **Forecast diagnosis, 3 h.** On the exposed archive only, separate representation error from prediction error for each of the eight commands and five paired initializations. Compare teacher-readout error to the direct endpoint model with the same held-out pairs. Keep the two nonresponsive commands. If the true-future readout itself cannot preserve the effect, redesign the representation before adding a planner. Treat this as a descriptive diagnosis.
3. **Decision diagnosis, 2 h.** Independently recalculate which sign changes are attributable to motion versus packet access using all four prices. Require a stronger comparator, positive excess information benefit and examples near both sides of the threshold before proposing another experimental bank. No goal or radius can become a new primary from these results.
4. **Record the decision, 1 h.** Review the error breakdown and the fixed-command comparison together. Retain the negative benchmark unless a new physical mechanism and a defensible decision are specified in advance. Log future changes in the local registers.

## What stays on hold

- **Forecast transfer.** The current exchange is simulator state conventions and evidence tables only. A predictive handoff would require both a separately demonstrated forecasting benefit and a decision that needs it. Never give a Study 01 predictor query-pair histories.
- **Confirmation.** Exclude all used families, settings chosen by inspection and pilot exposures. Establish independent splits, worthwhile margins and statistical power in a separate design before opening outcomes. No confirmation families have been assigned or reserved in this sweep.
- **Physical work.** Zero hardware trials. A later feasibility study could measure timing and repeatability. No powered robot comparison, second dynamics family, registration or submission is scheduled.

[Previous Study 01 plan](https://github.com/CLMNTGQ/Physical-JEPA/blob/6fb7d1cac38832045ac24f5a7b325fd9bdfb921b/nextstep.md) · [Previous Study 02 plan](https://github.com/CLMNTGQ/probe-or-step/blob/c84a85ab2effe4be432a15f3c1e5901ae7c41bec/nextstep.md)
