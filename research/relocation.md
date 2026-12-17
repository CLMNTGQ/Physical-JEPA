# Which memory carries the evidence?

17 December 2026 · [Standing plan](direction-a.md) · [Initial test](composition-lock.md)

## Why add this test?

The [locked seven-edge comparison](../results/composition/test_comparisons.csv) did not pass. Relative to the preselected learned alternatives the matrix memory has higher mean squared error in both domains. The adjusted intervals for comparator minus matrix span zero. Even the paired check on a single link has inconclusive differences between the proposed system and the comparison models.

This motivates a separate question about what the stored histories let **any** of these world models do. A drop in performance after randomly replacing a history could reflect an inconsistent input. A drop after deleting an edge could reflect an underpowered ablation. We instead create physical worlds in which the only informative memory moves, holding the queried futures fixed. This is a new, secondary study, decided after viewing the first test results. No neural model will be changed.

## The controlled intervention

The seven observed edges in order are $(0,1),(1,1),(1,2),(2,2),(2,3),(3,3),(3,0)$. The missing response joins body 0 to environment 0. Cut the evidence chain at one of its five internal edges. On the prefix side only, multiply body actuator scales by $s$ and environment response scales by $1/s$. In the spring system multiply masses and stiffnesses on that side by $s$ and leave damping multipliers unchanged. Every edge inside the prefix cancels the scale. The suffix is untouched. Only the edge crossing the cut changes. The two query nodes are on opposite sides in all five cases.

Use two equally likely versions $s=\exp(\pm0.30)$. For a fixed sign, the queried response stays exactly the same for all five positions. For a fixed position, the two versions have six identical known histories and different true query futures. Every candidate sees only one ordered set of histories per prediction. Neither the position, the alternative world nor the sign is an input. The intervention preserves individual parameter ranges, with narrowed interior base draws. This controlled population differs from the original independent draw distribution. It does not imply the same effects under arbitrary interactions.

## A lower bound independent of architecture

Fix a physical family. Let $Z_+,Z_-$ be the target embeddings of all eight futures. Let $\|x\|^2$ here denote mean squared coordinates. For any prediction $p$ which is identical on both versions,

$$
\tfrac12\sum_{b\in\{+,-\}}\|p-Z_b\|^2
= \|p-\tfrac12(Z_++Z_-)\|^2+\tfrac14\|Z_+-Z_-\|^2 .
$$

Write the second term as $B_Z$. It lower-bounds the loss of **every** predictor that ignores the changed edge. The analogous lower bound on physical regret is $B_R=\min_a\operatorname{mean}_b C_b(a)-\operatorname{mean}_b\min_a C_b(a)$, proved in the [composition protocol](composition-protocol.md). Both bounds even grant a blind model knowledge of the pair of possible futures. They hold for randomized strategies after averaging over their own randomness. The target map must be shared, fixed and common to all methods.

For each family and initialization, average the two losses at each position, then take the maximum across the five positions. Call this $W$. If a model ignores even one of the five internal links on every family, $W\ge B$ pointwise. A positive mean $B-W$ therefore rules out this class on average. It does not prove perfect disentanglement, correctness in every family or a distinctive advantage over a different architecture. The variance identity is elementary. The scientific test is to move evidence without changing the required future and to measure the worst location before averaging.

## Prospective evaluation on additional families

Use the 12 frozen test fits from the completed experiment and 1,024 new families per domain (seeds 79970 and 79971). No changes to weights, goals, plan menu or scoring. Use 10,000 paired crossed resamples of family and initialization indices. The four planned comparisons are $B_Z-W_Z$ and $B_R-W_R$ for the matrix model in the two domains, with two-sided 98.75% percentile intervals. A positive lower bound in both domains supports that capability for that metric. Show both scores even if only one passes. Other controls are descriptive, including additive memory, learned recursion, direct sensor prediction, and a model that sees only the outer two observations. Require exact agreement of the six invariant histories, numerical agreement of the query futures across positions and identical forecasts for the outer control. Report the proportion of cases with a physical change of optimal plan. This study cannot replace the original primary comparison.
