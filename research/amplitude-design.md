# Is a global amplitude error sufficient to explain the physical deficit?

28 December 2026 · Post hoc development protocol after [command routing](command-routing.md), before evaluating the projections below. The intact action-gap forecast has small amplitude. An underestimate alone would leave the right physical pattern. A different possibility is that the frozen reader and predicted changes point in unhelpful directions.

## Fixed comparison

Keep all five original paired models, the archived forward-position readers and the full 32-family table at 1,600 ms, including both launches, all eight actions and A/A. Cache every source-only code before accessing evaluation labels or actual futures. Compute signed changes d in the predicted code on A minus B. Route the command mean of d through each command's original reader to get a physical vector b. Route d minus its command mean through that same reader to get c. The original signed forecast is b+c. Apply the same linear contrasts to each part separately for the 28 action gaps and their high-minus-low load difference. Preserve signed effect as primary.

Measure squared distance from each full target vector to the following spans. Use one coefficient per column across all states and both blocks, allowing either sign. Report each block's separate lower bound too. Use the actual labels to compute an optimistic error floor separately per checkpoint and target, with no intercept, no saved predictor and no out-of-sample interpretation.

1. The intact b+c alone, allowing global rescaling.
2. Hold b fixed and allow arbitrary rescaling of c.
3. Allow b and c separate unrestricted gains. This space includes zero, the mean predictor and intact predictions. If its root error averaged over checkpoints still exceeds the corresponding direct XY score, even hindsight global reweighting of the two pathways cannot close that difference on this panel. Compare the pooled MSE and the two blocks as well. If the bound beats direct XY, it establishes only algebraic headroom.

## Actual-future control

As an evaluator check, replace just the centered part of d with the matching teacher's centered floor change from the scored launch and separately from the other launch. Keep b and all reader weights fixed, including their original scales. Also send the whole teacher change through the same reader. Keep both launch directions. These counterfactuals have privileged information and may combine incompatible codes. A failure even with the true command-dependent code means that exact recovery of this component alone would not ensure success through this reader. No conclusion about a different reader or a different sensor process. Do not select a model, degree of freedom or new target here.
