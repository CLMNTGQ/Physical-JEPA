# Physical memory for unseen combinations

17 December 2026 · [Standing directive](../AGENTS.md) · [Initial question](problem.md) · [Prior work](related-work.md) · [Secondary decoder study](transfer-results.md)

**What can a JEPA remember from separate physical interactions that lets it predict an action's consequences before it experiences their combination?** A loaded robot has walked on a rigid floor. The empty robot has walked on that floor and on foam. Can it predict its first loaded movement on foam, and when would that be impossible?

The first study found that a shared reference can affect a decision. A proposed scalar loss failed against direct prediction. Wider controls limited the forecast substitution finding. A subsequent study identified a predictor–decoder compatibility issue. Keep that study as an auxiliary diagnostic. It did not establish the central capability. The scientific question stays fixed, and the current change is to the memory and the evaluation.

## Current decision · 18 December 2026

[Latest evidence and limitations](evidence-results.md) · [Test specification](evidence-lock.md) · [What disagreement can reveal](evidence-theory.md)

We are studying **what a predictive model can recover from earlier physical interactions and when it must remain uncertain**. The first decision remains the operational test. A new combination of a known robot configuration and a known environment has never produced a transition for the model. The same memory must support several action forecasts and goals.

The new architecture misses all four primary superiority margins. Close that comparison. The controlled intervention identifies a narrower capability. Disagreement can be useful when the histories contain different evidence. Two forecasts can agree because the underlying records share the same source of error.

### The next decision within direction A

1. **Derive the limit of shared evidence.** Construct two physically valid families with the same permitted sensor histories, shared references and initial observation, yet different action effects. Distinguish an error shared by the observed paths from a perturbation specific to the missing pair. Name the observation required to tell them apart. If the full input already distinguishes the cases, restrict the bound to the representation actually shown to be ambiguous.
2. **Change only the evidence.** Under an equal budget of measured records, replace redundant records by an independent route through other body–environment pairs. In simulation check that the replacement resolves the shared error, leaves the target-specific perturbation unresolved, and changes some optimal plans on prespecified goals. Do not spend a target action or reveal the simulator parameters. Stop if the extra evidence cannot change predictions.
3. **Test a learned memory only if information is present.** Compare against the law-aware disagreement check, direct trajectories and the simpler learned predictor with independent perturbations. Freeze the intervention, new family splits, finite margins and uncertainty analysis before confirmation. Require improvement in predictive distributions and calibration within regimes. Report first-choice costs separately and condition claims of planning gains on them. Never tune on the 17 December families.
4. **Escalate only after replication.** Use an independent implementation and different physical setting. Pursue a visual world model and then sensor-matched MicroDuck validation only if an effect persists. Before a NeurIPS or ICLR submission, audit question, novelty, rigor, empirical strength, clarity and reproducibility against the 4/5 target. External review remains open.

For intuition, if two estimates are $X_i=Q+B+N_i$, replacing $(Q,B)$ by $(Q+h,B-h)$ preserves both estimates exactly. A third measurement of the same sum cannot break this symmetry. An independent reference could. This is a reduced example. An observational equivalence proof for the complete physical sensor histories is still needed.

## Initial execution plan

| Priority | Action | Decision rule |
| --- | --- | --- |
| 1 | Check precedents in memory, compositional dynamics, analogies and graph completion. Specify exactly what the learner observes. | Reuse established algebra openly. A missing pair or a new name is insufficient novelty. |
| 2 | Derive a condition for reconstructing the response of an unseen pair along connected histories and exhibit two indistinguishable worlds. | State which assumptions permit transfer and which ambiguity persists even for a perfect learner. |
| 3 | Learn an action-conditioned predictive memory from sensor histories with no physical parameter or cost supervision. Train on three histories, evaluate on longer chains without updating any weights. | Compare directly in a shared future representation. Include a learned alternative, a simple compositional baseline and an ablation of the connecting history. |
| 4 | Use separate mechanical laws, fresh test families, paired initializations and a decision metric with no refitted goal-specific decoder. Check an unresolved interaction and the effect of perturbing evidence. | Limit the conclusion to the tests that pass. Separate algebra supplied by design from information learned from data. |
| 5 | Run a second implementation check, publish code, exact settings, failures and a short research report. | Decide whether richer observations, stronger comparators or more theory will actually resolve an open question. |
| Conditional | Independent reproduction, comparison to established visual world models, then a sensor-matched MicroDuck study if the simulation advantage survives. | No claim about public checkpoints, hardware, conference readiness or outside assessment without evidence. |

The initial task is the shortest path through the memory graph. Longer paths ask whether the model learned a reusable operation. They preserve the original question. A model that merely memorizes a particular three-history template should be challenged by the new lengths. A model can also perform well on longer paths because a simple physical estimator solves the problem. That control matters equally.

## Record of decisions

- 17 December. Return the main research line to memory and transfer. Retain the decoder report, all historical protocols and score tables. Do not optimize the decoder further as a substitute for testing the memory. The immediate experiment changes the number of related episodes available at inference while keeping first action, entire-family splits and no local adaptation.

- 17 December. [Prospective composition study](composition-protocol.md) and [evaluation lock](composition-lock.md). Fit the sensor JEPA and five neural controls on three histories and evaluate on three, five and seven. The matrix model misses both primary superiority tests. Performance on a longer evidence chain is shared by several models. The [first paired check](../results/composition/test_pairs.csv) confirms the importance of using a connecting observation but does not establish a distinctive benefit of the matrix memory.
- 17 December. [Secondary protocol](https://github.com/CLMNTGQ/Physical-JEPA/commit/dccec9a4490780679afe985486f1e8182ffed2de) following the negative comparisons. Move the only changing history across five internal positions with the target pair held fixed across positions. Evaluate additional families under the [blind-prediction lower bound](relocation.md) without changing the model. Matrix, additive, learned and trace methods use the evidence for prediction. The result does not establish better physical choices. Retain the null comparisons and keep uncertainty about transfer central.
- 17 December. A post hoc [amplitude sweep](../results/composition/resolution.csv) shows saturation for strong signals and poor resolution of small changes on the planar platform. The raw trajectory control greatly reduces spring decision cost. Rebuilding the models in a second directory and replaying the frozen bundle reproduced all 17 CSVs. The [active paper](../paper/main.tex) now leads with physical memory. The [decoder paper](../paper/decoder-transfer.tex) is preserved unchanged as a separate diagnostic.

## Transferability experiment proposed on 17 December

[Next experiment and decision criteria](transferability-plan.md) · Design before confirmation. Compare repeated measurements with distinct histories at equal cost.

The study asked whether a predictive memory can learn **which physical effects transfer when separability is only approximate**. The design above gives the learners a known graph and exactly composable physics. Relax these conditions in a measured way before making a generalization claim.

1. Vary an interaction term independently of the noise in measured histories. Include a completely invisible interaction as a negative control and a partly observed interaction that leaves evidence in other related pairs. Keep the target pair unseen.
2. Compare candidate predictive distributions on held-out futures and first-plan regret on new goals. Match the budget of sensors, stored features and trainable parameters against direct trajectory, problem-specific physical and learned recursive controls. Include an estimator that detects when it has insufficient evidence.
3. Before any new test, lock a measurable improvement over the best development comparator on both identifiable and ambiguous cases. Evaluate calibration of predicted action differences on entire physical families. If the check fails, bound the result and retain the strongest simple control.

The publication target remains open. Seek external review for novelty, rigor and empirical scope only with an auditable package. A public visual implementation and MicroDuck stay downstream of a reproducible world-model effect. The user has authorized small changes of method within this question.
