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

## Research question

Which parts of past trajectories must a predictive world model retain to choose between actions under a new combination of familiar mechanisms?

The distinction matters when two motions end at the same place. A fast object that hit a stop early and a slow one that just reached it have identical endpoints. Their responses to a new load can differ. The timing of the motion may carry exactly the information the next decision needs.

We study two separate limits.

1. **Available evidence.** Even a perfect learner can face two compatible worlds that demand opposite choices. We derive the cost of this ambiguity for two plans.
2. **Learned memory.** A representation can discard evidence that the full history contained. We propose testing whether predicting a missing trajectory in a shared embedding space preserves this information better than direct alternatives.
