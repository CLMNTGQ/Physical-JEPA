# Physical-JEPA

**What should travel with the robot?**

*Compositional memory for a first decision under unseen physical combinations*

Research note · 16 December 2026 · Theory and initial finite-law optimization tests. Physical evaluation in development.

A robot has walked on a rigid floor with and without a payload. It has also walked on a compliant floor without the payload. On its first visit to the compliant floor **with** the payload, should it choose a short or a long stride?

| Body configuration | Rigid floor | Compliant floor |
| --- | --- | --- |
| Unloaded | Shared reference | Evidence about the floor |
| Loaded | Evidence about the body | **Predict before acting** |

Each known cell contains action and sensor histories. The model sees how the sessions are related and a pre-action observation. It gets **zero transitions** from the missing cell, even for calibration. A decision can select a whole sequence of commands.

## Current experiments

[Replica theorem and proof](research/replication.md) · [Study design](research/pilot-protocol.md) · [Initial fits](results/finite_mlp.csv) · [Order comparison protocol](research/order-protocol.md) · [Mechanical pilot protocol](research/mechanical-protocol.md) · [Independent check](experiments/exact.py)

## Current result

> How much predictive capacity does a world model need to keep the physical effect that changes the first decision?

Suppose a light indicates which gait was requested and another sensor identifies the recording session. Neither helps predict slip. Together they can mimic a change in the effect of the command from one session to the next. A predictor with limited output width can give their combination priority over the movement that matters.

The [width theorem](research/capacity.md) counts how many such combinations can displace the useful signal. In the finite model, the smallest width that preserves it at **every** population optimum equals one plus the number of nuisance products that score at least as highly. Width counts standardized, mutually orthogonal future features. Both plans are scored without a shortcut from the histories to the decision.

| Finding | Limit of the claim |
| --- | --- |
| [Three distracting cues can beat the physical signal](research/capacity.md#a-higher-order-reversal) even when every pair loses. In this example the [paired objective reduces the required width from eight to two](research/capacity.md#how-much-can-the-paired-loss-save) at the population optimum. | The count depends on the strength of the cues, their location and the chosen training criterion. |
| [A paired loss](research/paired-objective.md) rewards predictable changes in an action effect when one source history varies. | Training needs conditionally independent, physically coherent records with matching retained evidence. Inference uses one record. |
| [The Bayes rule, direct prediction of squared displacement and an adequate embedding](research/decision-bounds.md) reach the same best expected decision. | A benefit for JEPA with finite data, limited computation or a new observable remains unproven. |

The [critical review](research/review.md) explains why the missing combination alone cannot support a novelty claim. A model can also predict how much a cost changes without ever changing the preferred stride. Both the information available and the actual decision have to be checked.

## Original question

Which parts of past trajectories must a predictive world model retain to choose between actions under a new combination of familiar mechanisms?

The distinction matters when two motions end at the same place. A fast object that hit a stop early and a slow one that just reached it have identical endpoints. Their responses to a new load can differ. The timing of the motion may carry exactly the information the next decision needs.

We study two separate limits.

1. **Available evidence.** Even a perfect learner can face two compatible worlds that demand opposite choices. We derive the cost of this ambiguity for two plans.
2. **Learned memory.** A representation can discard evidence that the full history contained. We propose testing whether predicting a missing trajectory in a shared embedding space preserves this information better than direct alternatives.

The [worked example](research/theory.md#4-a-slider-with-a-hard-stop) gives an exact separation between endpoint and trajectory information. An elementary physical estimator solves that example. The [general result](research/theory.md#3-what-a-goal-independent-record-must-preserve) gives a criterion for merging histories when the goal will be specified later. In the two-plan, linear-cost setting, different magnitudes can be harmless, while a change in direction can force a wrong choice. The open question is whether a learned model can preserve these distinctions in richer dynamics.

## Reading guide

| Note | What it establishes |
| --- | --- |
| [Capacity and simultaneous distractions](research/capacity.md) | Width thresholds, ties, higher-order interactions and a limitation of loss reweighting |
| [Decision bounds](research/decision-bounds.md) | Exact competitors, imperfect forecasts and the role of numerical precision |
| [Paired objective](research/paired-objective.md) | Sampling conditions, population proof, gradients and failure cases |
| [Critical review](research/review.md) | Which claims survive, why a direct predictor can match the decision, and what would change the verdict |
| [Reference information](research/reference-information.md) | The scalar case and its four feature-selection criteria |
| [Problem](research/problem.md) | Information available before action, target quantity, assumptions and failure cases |
| [Theory and proofs](research/theory.md) | Worst-case decision regret, a geometric criterion for sufficient memory and a constructive counterexample |
| [Proposed JEPA](research/method.md) | How source histories condition latent predictions and how predictions determine a choice |
| [Evaluation plan](research/evaluation.md) | Matched comparisons, leakage checks, primary outcome and reasons to abandon a claim |
| [Position in the literature](research/related-work.md) | Closest precedents and the narrower contribution still to be tested |

The intended scope is locomotion and manipulation. MicroDuck is a candidate for later physical validation. The finite-law results concern a constructed distribution. Generalization to physical tasks requires separate evidence.

## Reproduce the algebra

Run from the repository root with Python 3.10 or later, NumPy and SymPy. The checks were run with Python 3.12.16, NumPy 2.3.5 and SymPy 1.14.0.

    python -B research/check_identities.py
    python -B research/check_capacity.py

The [scalar check](research/check_identities.py) verifies the finite probability identities. The [width and loss checks](research/check_capacity.py) use rational calculations, symbolic derivatives and fixed matrices to test the [NumPy objective](research/paired_objective.py). Neither command trains a network or runs a simulator.
