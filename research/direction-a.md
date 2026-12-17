# Physical memory for unseen combinations

17 December 2026 · [Standing directive](../AGENTS.md) · [Initial question](problem.md) · [Prior work](related-work.md) · [Secondary decoder study](transfer-results.md)

**What can a JEPA remember from separate physical interactions that lets it predict an action's consequences before it experiences their combination?** A loaded robot has walked on a rigid floor. The empty robot has walked on that floor and on foam. Can it predict its first loaded movement on foam, and when would that be impossible?

The first study found that a shared reference can affect a decision. A proposed scalar loss failed against direct prediction. Wider controls limited the forecast substitution finding. A subsequent study identified a predictor–decoder compatibility issue. Keep that study as an auxiliary diagnostic. It did not establish the central capability. The scientific question stays fixed, and the current change is to the memory and the evaluation.

## Execution plan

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
