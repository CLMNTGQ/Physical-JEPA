# Physical-JEPA

**What should travel with the robot?**

*Compositional memory for a first decision under unseen physical combinations*

Research note · 16 December 2026 · Theory and proposed study. No empirical results yet.

A robot has walked on a rigid floor with and without a payload. It has also walked on a compliant floor without the payload. On its first visit to the compliant floor **with** the payload, should it choose a short or a long stride?

| Body configuration | Rigid floor | Compliant floor |
| --- | --- | --- |
| Unloaded | Shared reference | Evidence about the floor |
| Loaded | Evidence about the body | **Predict before acting** |

Each known cell contains action and sensor histories. The model sees how the sessions are related and a pre-action observation. It gets **zero transitions** from the missing cell, even for calibration. A decision can select a whole sequence of commands.

## Current assessment

**[Read the critical review](research/review.md).** The missing combination has a close precedent in a 2022 physical prediction study. A direct predictor can reproduce the deployed JEPA decision. We therefore ask a narrower question.

> When a predictor has room for only one future feature, can the shared reference reveal which action effect is worth preserving?

The shared reference in the table is the unloaded robot on rigid ground. It shares neither target factor. Its value lies in connecting the two other experiences. If the robot's past movement changes the size of an expected error but never changes the preferred stride, that history has no value for this particular choice.

The [new analysis](research/reference-information.md) gives a finite example with a precise success region and a failure region. A cue identifying the command can combine with a cue identifying the session and fool the proposed training criterion. A direct predictor of a suitable physical moment also solves the example. This leaves an empirical question about the allocation of limited prediction capacity.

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
| [Critical review](research/review.md) | Which claims survive, why a direct predictor can match the decision, and what would change the verdict |
| [Reference information](research/reference-information.md) | A new derivation comparing four idealized learning criteria under the same restriction |
| [Problem](research/problem.md) | Information available before action, target quantity, assumptions and failure cases |
| [Theory and proofs](research/theory.md) | Worst-case decision regret, a geometric criterion for sufficient memory and a constructive counterexample |
| [Proposed JEPA](research/method.md) | How source histories condition latent predictions and how predictions determine a choice |
| [Evaluation plan](research/evaluation.md) | Matched comparisons, leakage checks, primary outcome and reasons to abandon a claim |
| [Position in the literature](research/related-work.md) | Closest precedents and the narrower contribution still to be tested |

The intended scope is locomotion and manipulation. MicroDuck is a candidate for later physical validation. All claims about learned performance remain hypotheses.
