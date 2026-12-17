# Can the original cost decoder survive a predictor update?

17 December 2026 · [Manuscript](../paper/decoder-transfer.tex) · [Test design](transfer-lock.md) · [Review guide](independent-review.md)

**Decision.** Refit the cost decoder when assessing this predictor update. The original 128 labeled families suffice to reduce the mean penalty from keeping the previous decoder. Neither sensor system passes the planned test of practical superiority. The evidence supports a diagnostic for this experiment. It does not show that the JEPA is the preferred planner.

## How this question arose

| Stage | What was fixed | What happened |
| --- | --- | --- |
| [Archive and width protocol](https://github.com/CLMNTGQ/Physical-JEPA/commit/9535bae918ac4bc1c28be75870a7e57cf3a07169) | Flexible decoders, matched labels, 1, 8 and 32 outputs, temporal and masked controls | The original affine checks reproduced. Separately refitting a nonlinear readout on exact forecasts retained the scalar direction. |
| [After development](https://github.com/CLMNTGQ/Physical-JEPA/commit/cd9bf2d0646b572d6de54ce9aedc92297598a979) | Added refitting after an actual predictor update as a secondary comparison | The primary [oracle substitution](../results/v2/test_effects.csv) has inconclusive effects for wider stance models. All 120 updated fits lower latent error. |
| [Choice between versions](path-decision.md) | Check a perfect chooser before learning a selector | Neither wide model offered enough gain. The [direct control](../results/v2/direct_bound.csv) also beat the best possible choice in scalar stance. No selector was trained. |
| [Transfer design](https://github.com/CLMNTGQ/Physical-JEPA/commit/75ccdff8dbc4d4a772f49f5af4b79795c4b11631) | Change the physics and evaluate a real update to an eight-dimensional predictor with a frozen encoder | Two separate sensor domains plus a secondary image adaptation of the disk task. This is a new exploratory study. |
| [Before generating transfer outcomes](https://github.com/CLMNTGQ/Physical-JEPA/commit/4eb35c376fc88993aa2a8187a806c260714be883) | Family and seed budgets, primary goal, controls, margins and paired intervals | Both recovery tests pass. Neither system clears its required margin. |
| After transfer scores | Crossed decoders, decision counts, alternative heads, finer time step for rescoring and independent scoring arithmetic | These checks use the same test data. They should not be counted as new primary tests. |

Checkpoints are project records. No external preregistration or review has taken place.

## The four planned comparisons

[Plan scores by seed](../results/v2/transfer_test_scores.csv) · [Frozen target error](../results/v2/transfer_test_models.csv) · [Effects](../results/v2/transfer_effects.csv) · [Configuration](../results/v2/transfer_design.csv)

For each goal, compare the cost of the chosen sequence to the best of four available sequences. Average the two horizon regrets within one family. The third goal penalizes the peak over integration steps. It was designed during simulation development, absent from pretraining, available to the decoder on the readout families and withheld from comparator selection. The two sensor domains have distinct sets of 384 new families. Sixteen initializations include the six development fits.

All four comparisons use reference regret minus regret after refitting. Each interval uses the 0.625th and 99.375th percentiles of 10,000 paired crossed resamples of seeds and families. The 98.75% level accounts for four contrasts instead of the two in the initial outline. It covers neither model selection nor auxiliary analyses.

| Sensor task | Reference | Difference | Interval | Required lower bound | Outcome |
| --- | --- | ---: | --- | ---: | --- |
| Disk | Updated predictor with old decoder | 0.039260 | [0.007290, 0.086120] | 0 | Pass |
| Spring | Updated predictor with old decoder | 0.002020 | [0.000596, 0.003861] | 0 | Pass |
| Disk | Mean of the two old-decoder costs | 0.011862 | [−0.001810, 0.032693] | 0.040981 | Fail |
| Spring | Original predictor and decoder | 0.000330 | [−0.000065, 0.000773] | 0.006753 | Fail |

The effect against the initial disk system is 0.004742 [−0.003517, 0.018525]. The stricter comparison uses raw-input regression chosen on development. The disk effect is 0.017841 [0.002680, 0.031642] and the spring effect is −0.001835 [−0.002830, −0.000878]. In the latter case raw regression beats the refitted system for all 16 seeds.

**The practical margin could not be reached on this sample.** The margin was set to 5% of random regret on two other development goals. The selected controls incur only 0.029173 and 0.004354 on the peak-sensitive test goal. Even zero regret would leave the achieved differences below both margins. Retain the original criterion. The separate comparison against direct alternatives is informative even without a minimum effect. Any follow-up should check attainable headroom on independent development data and define useful differences in physical units before evaluating a new test sample.

## Where the recovery comes from

[Crossed decoders](../results/v2/swap_effects.csv) · [Decisions](../results/v2/decision_check.csv) · [Scoring audit](../results/v2/score_check.csv) · [Time step check](../results/v2/transfer_numerics.csv)

For $R_{ij}$, index $i$ denotes predictor version and $j$ the version on whose outputs the decoder was fitted. Both use the same labels. The sum of the regrets of crossed pairs minus the sum of matched pairs is $D=R_{10}+R_{01}-R_{00}-R_{11}$. A purely additive score in predictor and decoder identities gives zero. This contrast includes changes to standardization, centers and weights.

| Setting | Initial | Old decoder after update | New decoder on initial forecasts | Matched update | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disk sensors | 0.022053 | 0.056571 | 0.054895 | 0.017310 | 0.072102 |
| Spring sensors | 0.004354 | 0.006044 | 0.005945 | 0.004024 | 0.003611 |
| Disk images | 0.011536 | 0.064964 | 0.028598 | 0.008022 | 0.074004 |

The interaction is positive on average with RBF or quadratic decoders. The linear reverse swap on disk sensors improves mean regret. The result depends on the readout. A linear alignment trained without cost labels gives regrets of 0.026471, 0.005100 and 0.042075.

The following frequencies average over all 16 seeds, 384 families and two durations. Ties are retained in the denominator. The 12,288 decisions per setting share families and trained models.

| Setting | Lower latent error and more costly choice under old decoder | Same event after refit | Refit helps vs old | Refit hurts vs old |
| --- | ---: | ---: | ---: | ---: |
| Disk sensors | 11.95% | 5.28% | 11.79% | 6.09% |
| Spring sensors | 10.78% | 3.56% | 10.82% | 3.13% |
| Disk images | 22.05% | 5.19% | 22.09% | 3.32% |

The first two columns compare with the initial system. Latent error averages both paths, four candidates and eight coordinates for each decision. Both remaining columns compare the two decoders on the same updated forecasts. A different choice can reduce regret even when it remains suboptimal. In disk pushing with sensor inputs the refit saves 0.048214 and loses 0.008954 per decision, for a net reduction of 0.039260. The median reduction across the 16 seeds is 0.020020. The mean is sensitive to a few large differences.

**Even perfect switching has limits.** A hindsight choice of either matched version for each decision gives 0.010242 and 0.003486 on sensors. Test leaders reach 0.008658 with trace prediction on the disk and 0.002189 with raw regression on the spring. These test leaders were identified retrospectively. The calculation bounds a selector between those two versions on these families, not a planner that can choose another sequence.

## Position in the literature

[You et al., Appendix E](https://arxiv.org/abs/2610.25013), [Cheung and He](https://arxiv.org/abs/2610.19375) and [Wasinger et al.](https://arxiv.org/abs/2612.07580) already motivate separating latent prediction, plan ordering and module-level diagnoses. [Time-to-Goal](https://arxiv.org/abs/2611.05847) and [Progress-JEPA](https://arxiv.org/abs/2607.25337) address temporal ordering. [Drift-JEPA](https://arxiv.org/abs/2612.22331) studies accumulated autoregressive error. The present comparison measures decoder compatibility under the same frozen encoder, task labels, candidate menu and physical families. It uses a direct prediction for each plan. A priority claim requires an independent literature assessment. The small [LeWorldModel](https://arxiv.org/abs/2603.19312) adaptation uses new weights and simulated images.
