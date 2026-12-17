# Can a three-history JEPA reuse its memory on a longer chain?

17 December 2026 · [Research question](direction-a.md) · [Initial memory proposal](method.md)

## Prior art and scope

A targeted search of the literature on physical analogies, compositional dynamics, memory and group structure gives the following constraints. These links identify papers, not evidence that a priority claim has been established.

- [Wang et al., CogSci 2022](https://haoliangwang.github.io/assets/papers/Generalizing_physical_prediction_by_composing_forces_and_objects.pdf) already study predicting a missing force–object combination. [LeMémoire](https://arxiv.org/abs/2611.38780) conditions a JEPA on a persistent memory of transitions in the current world. [Scaling to Adapt](https://arxiv.org/abs/2611.38657) studies in-context adaptation with a frozen predictor. We ask about zero target-pair experience and lengths of the evidence chain absent from training.
- [Yi et al.](https://arxiv.org/abs/2612.07233) couple separately learned robot and payload models via a physical wrench interface. Our learner receives only trajectories and the ordering of related pairs. It has no body labels or physical force interface at inference.
- [Dats](https://proceedings.mlr.press/v326/dats26a.html) studies analogies via latent translations. [Keurti et al.](https://proceedings.mlr.press/v202/keurti23a.html) learn group structure from transitions. [World Models as Group Actions](https://arxiv.org/abs/2605.24578) addresses composition of actions. Here we compose evidence about different physical pairs before comparing candidate commands. The additive analogy is an essential control.
- Matrix completion and synchronization already use paths, inverses and consistency. See [Király et al.](https://jmlr.csail.mit.edu/papers/volume16/kiraly15a/kiraly15a.pdf) and [FAST-Sync](https://arxiv.org/abs/2609.38594). The algebra below is an inductive bias. The empirical question is whether a small predictive embedding can learn a reusable coordinate system from sensor data and retain it across longer chains. The current implementation is a controlled test, not a claim of a new algebra or of priority.

## What is identifiable?

Take responses $G_{ij}=E_j B_i$ with invertible matrices for body $i$ and environment $j$. Edge $ij$ stores two commanded sensor histories. On the chain $00,10,11,21,22,\ldots,nn$ the missing response is $G_{0n}$. Starting with $Q_0=G_{00}$, use

$$
Q_r=G_{rr}G_{r,r-1}^{-1}Q_{r-1}=E_rB_0 .
$$

Indeed $G_{rr}G_{r,r-1}^{-1}=E_r E_{r-1}^{-1}$, so induction gives the result even if the operations do not commute. With $E_j$ replaced by $E_j S^{-1}$ and $B_i$ by $S B_i$, every observed edge is unchanged. Individual hidden factors need not be identifiable. On disconnected components the basis can be changed independently, altering the query while leaving the evidence unchanged. This argument assumes a rich enough matrix class. It does not assert that every restricted physics family is ambiguous without a connecting edge.

**Stability.** If the true update is $T_r=E_r E_{r-1}^{-1}$ and $Q_r=T_r Q_{r-1}$, any approximate update satisfies
$$
\|\widehat Q_r-Q_r\|\le \|\widehat T_r\|\,\|\widehat Q_{r-1}-Q_{r-1}\|+\|\widehat T_r-T_r\|\,\|Q_{r-1}\|.
$$
Add and subtract $\widehat T_r Q_{r-1}$ and apply a submultiplicative norm. Exact cancellation does not guarantee learned stability. We will measure error at three, five and seven histories.

**Invisible interaction.** Two equally likely target-specific couplings can give different future traces for exactly the same histories. For physical plan costs $C_+,C_-$, every history-only rule has expected regret at least
$$
A=\min_a \tfrac12(C_+(a)+C_-(a))-\tfrac12(\min_a C_+(a)+\min_a C_-(a)).
$$
The rule must use the same distribution over actions in both worlds. Its mixture cost cannot be less than the best individual action under the mixture. A positive value certifies ambiguity even with perfect memory. The two hidden variations are a constructed evaluation, not learnable labels. Agreement between paths cannot detect an invisible interaction.

## Development plan before training

1. Use a planar platform with anisotropic force transmission, drag and two independent calibration commands per known pair. Separately use a driven nonlinear spring with hidden mass, stiffness and damping. Only sensor trajectories, known action menus and path order are inputs. Do not feed fitted simulators, physical parameters, target-pair observations or costs to the neural methods.
2. Train a common predictive target space on training data alone and keep it fixed across comparisons. Fit action-conditioned predictors using only three-edge contexts. The proposed memory maps each history to an invertible two-by-two matrix. Compose matrices in the indicated order, using the same operation at test. Compare a vector sum with alternating signs, a learned recursive operation and a connecting-history ablation. Include a physical identification control with its extra assumptions disclosed. Predictive training may use target observations on training families only.
3. At evaluation each family has the same missing body and environment across lengths, with distinct intermediate pairs. Average over commands within a family. The primary metric is squared error on action-conditioned future embeddings at seven edges. Report three and five, an intervention on the reference, goal-based first-plan regret using a fixed metric, plus a hidden-interaction lower bound. Retain the restricted nature of simulated laws in any claim.
4. Use development-only models to check computation, lack of collapse, comparator choice and error scale. Fix budgets, uncertainty, baselines, test seeds, margins and implementation on GitHub before generating test families. Do not search on the final comparison. Only generalize across both systems if both meet the criterion. A success on one system supports a narrower claim. No claim of superiority over model-based identification or over public JEPA checkpoints follows from the neural comparisons.
