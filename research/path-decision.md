# Can a choice between predictors make a material difference?

[Prespecified width comparisons](decoder-protocol.md) · [Evaluation lock](https://github.com/CLMNTGQ/Physical-JEPA/commit/cd9bf2d0646b572d6de54ce9aedc92297598a979) · [Paired intervals](../results/v2/test_effects.csv) · [Path pilot](../results/v2/paths.csv)

## First decision

The original scalar result survived the nonlinear decoder on fresh groups. The oracle minus learned effect was +0.010424 for stance and −0.023165 for grasp. The primary evidence at wider representations is different.

| Mechanical response | Outputs | Refit oracle minus learned | Adjusted 98.75% paired interval |
| --- | ---: | ---: | --- |
| Grasp | 8 | −0.001042 | [−0.001463, −0.000678] |
| Grasp | 32 | −0.001533 | [−0.002350, −0.000769] |
| Stance | 8 | +0.00000653 | [−0.00000990, +0.00005024] |
| Stance | 32 | +0.00022671 | [−0.00002090, +0.00069394] |

No adjusted interval in stance excludes zero. At 32 the stance effect changes sign after deleting the 1% of groups with largest absolute seed-averaged change. The general reversal claim is therefore suspended. More output coordinates also change whitening, parameter count and optimization. These are configuration comparisons, with no causal interpretation for width in isolation.

Refining the predictor reduces its latent error in all 120 fits. At width eight in grasp, retaining the original nonlinear readout takes mean regret from 0.001288 to 0.006159. Recalibration brings it to 0.001631. Stance gives 0.000008, 0.000162 and 0.000006. The fresh-data recalibration comparison was added after development. It motivates testing a predictor update with and without refitting the downstream head.

## The ceiling on a selector

For a fixed state and goal let the two predictors propose plans with realized regrets $R_0,R_1$. Any rule selecting one has mean regret at least $\mathbb E[\min(R_0,R_1)]$. Subtract that lower bound from the regret of a fixed alternative to obtain an upper bound on the possible gain. A third policy that averages predicted costs can also outperform this chooser by selecting a different plan in larger menus.

In an exploratory pilot, sample 512 independent families per domain. Three independent row factors and three column factors are uniform on [−0.5, 0.5]. The same target row and target column are held fixed across two disjoint triplets of histories. Either triplet determines the same effective physical coordinate by composition. The two predictors use the same radial basis readout. Each averages decoded costs over the two paths. Compare the perfect chooser to the best pooled mean regret among the two fixed policies and their cost average. This sample calculation is a feasibility check, with no inferential claim.

| Domain | Outputs | Maximum gain over best fixed alternative | Margin |
| --- | ---: | ---: | ---: |
| Grasp | 1 | 0.003361 | 0.004436 |
| Grasp | 8 | 0.000445 | 0.004436 |
| Grasp | 32 | 0.002180 | 0.004436 |
| Stance | 1 | 0.001716 | 0.000859 |
| Stance | 8 | 0.000006 | 0.000859 |
| Stance | 32 | 0.000028 | 0.000859 |

Only scalar stance retains enough headroom against these alternatives. Direct regression can only reduce the ceiling. At width eight in grasp, keeping the 80% of cases with the smallest disagreement gives regret 0.000950. Simply retaining the largest decision margins yields 0.000120. This coverage analysis was added after the initial ceiling calculation. No wide-model selector will be trained on these tasks. The scalar stance exception will be checked against a direct fixed comparator before any selector training.

## Next bounded test

The plan requires limiting conclusions to the mechanism if the original reversal fails. Additional tasks will be independent **exploratory transfer checks** of decoder compatibility after a real, non-oracle refinement. They cannot rescue the original hypothesis. Use a sliding body with off-center forcing and a driven nonlinear oscillator with different physical compositions. Train the representation before exposing task costs. Reserve a new goal family and fresh physical families. Include a small pixel-based, action-conditioned JEPA adaptation as a separate transfer control. Lock the test sizes, scoring and comparator rule after development, before generating test groups. A gain in a fixed-readout control alone will never suffice to support a method claim.

## Outcome

The [direct control](../results/v2/direct_bound.csv) scored 0.000033 in scalar stance against 0.004163 for the perfect switch. The selector was stopped. See the [subsequent transfer results](transfer-results.md) for the separate study of decoder compatibility.
