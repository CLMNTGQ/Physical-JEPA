# What path disagreement tells a predictive memory

18 December 2026 · [Standing question and next test](direction-a.md) · [Frozen specification](https://github.com/CLMNTGQ/Physical-JEPA/commit/431ef52afda50f950ff587e2f3dfced9e9db3a80) · [All 30 comparisons](../results/evidence/decisions.csv) · [Every test condition](../results/evidence/test_scores.csv) · [Fits on partial overlap](../results/evidence/test_fits.csv)

**Decision. Close this architecture comparison.** The proposed model clears none of the four primary forecast margins and none of the four decision margins. Its learned uncertainty depends on disagreement between sources of evidence. A simpler predictor that uses the physical laws and checks the same disagreement remains a strong alternative. A general improvement in JEPA or real-robot decisions has not been established.

## 1. Primary result

Two seven-pair histories, one shared pair, no observations from the target pair. Each regime has the same 1,024 held-out families per domain. The predictors see no regime label. Eight training populations and two paired initializations per population provide 16 fits per neural method and domain. We report all 256 confirmation fits, in addition to the 64 development fits. Smaller energy scores are better.

| Domain | Persistent interaction | Adaptive | Development reference | Adjusted interval for 5% margin |
| --- | --- | ---: | ---: | ---: |
| Spring | Absent | 0.08520 | 0.01074, physical inversion | [−0.08424, −0.06751] |
| Spring | Present | 0.37408 | 0.37810, trajectory predictor | [−0.02290, −0.00661] |
| Platform | Absent | 0.17949 | 0.04239, physical inversion | [−0.16496, −0.12527] |
| Platform | Present | 0.47733 | 0.48555, no gate | [−0.02039, −0.01174] |

A positive lower bound for $0.95 S_{\mathrm{ref}}-S_{\mathrm{adaptive}}$ was required. The two favorable point estimates with interactions correspond to 1.06% and 1.69% lower loss. These intervals test the specified margin. With full effects the candidate's first-plan regret is 0.007250 versus 0.006850 on the spring and 0.001207 versus 0.000952 on the platform. Absolute regret scales differ by domain.

## 2. A narrower result about memory

The number of records is fixed. Two predictions of the same untried pair may disagree because the routes have different physical errors. The adaptive model can use this discrepancy to change how widely it samples plausible responses. We isolated this input by exchanging only the information sent to the uncertainty scale between matched simulations with and without interactions. All remaining inputs and random draws are fixed. The swapped model requires privileged information and is a diagnostic corruption.

| Energy penalty from changing the scale input | Spring | Platform |
| --- | ---: | ---: |
| Partly overlapping routes | 0.04289 [0.03501, 0.05143] | 0.02111 [0.01659, 0.02582] |
| Remeasured identical route | 0.00024 [−0.00007, 0.00070] | 0.00014 [0.00003, 0.00028] |
| Difference between penalties | 0.04265 [0.03486, 0.05108] | 0.02097 [0.01649, 0.02568] |

Both penalties on remeasurement lie within the equivalence tolerance of ±0.003. Both differences exceed the prespecified 0.005 margin. The [supplementary calculation](evidence-theory.md) derives a case in which disagreement is informative about squared error only when the paths have different persistent effects. Its assumptions do not establish the result for a neural network.

The candidate beats an uncertainty estimate based on record counts and training residuals by 10.71% and 6.27% on the balanced mixture. It also beats independently permuted action samples beyond the 2% margin. But learned uncertainty without explicitly sharing the same perturbation across remeasurements performs slightly better on average. Removing the disagreement gate shows a reliable gain for the gate above 2% only on the spring.

**Stronger explanation to keep.** With the equations supplied, the simple `switch` estimator compares disagreement with the estimated sensor noise. On the equal mixture its scores are 0.19722 and 0.26842 versus 0.22964 and 0.32841 for the candidate. These pooled comparisons are descriptive. Neither method gets to choose the reference according to the true regime at inference. The simpler learned `ungrouped` control also remains competitive at 0.22882 and 0.32527.

## 3. Where calibration fails

| Coverage of the 20-sample range | Spring | Platform |
| --- | ---: | ---: |
| Partial overlap, pooled regimes | 89.31% | 89.32% |
| Partial overlap, exact composition | 97.40% | 97.54% |
| Partial overlap, persistent interactions | 81.22% | 81.11% |
| Partial overlap, two invisible sign alternatives | 80.80% | 80.50% |
| Repeated route, persistent interactions | 66.55% | 69.95% |

For independent draws exchangeable with a continuous observation, the expected range coverage is $19/21$ or 90.48%. Only the pooled coverage test clears the ±5 percentage point equivalence band in both systems. The two fixed signs stress a different target distribution. The undercoverage is also visible with the simulator's continuous perturbation. Agreement is particularly misleading when the same physical pair is measured repeatedly. Coverage is averaged over coordinates and families. It does not imply simultaneous coverage of all actions.

## 4. Audit and implications

The tests use 20,000 paired crossed bootstrap draws and two-sided Bonferroni intervals across 30 registered contrasts. The eight training populations constrain tail precision. The target encoder is shared. The relation graph is supplied. The half-step checks, physics controls, and [earlier pilot](evidence-pilot.md) do not replace external replication. The [verification script](../experiments/evidence/verify.py) separately recomputes 2,048 family scores and regrets for the first adaptive test fit in each domain, checks that changing only the hidden sign leaves histories unchanged, and checks duplicates and path exchange. The exchange check must transport the shared random variable with the physical pair. An initial verification script swapped an unused independent draw into that slot. Correcting this check changed no predictor, score or locked contrast.

After scratch storage was cleared, the numerical study was rebuilt from the frozen GitHub commit with unchanged seeds. This is a repeat computation on the same families. It adds no independent observations.

**Next scientific question within direction A.** What observable property of earlier interactions bounds the common error of two paths even when they agree? Start from two families with matching disagreement and different shared errors. Prove what additional information is necessary to distinguish them. Consider a third path with no common intermediate pair only if it resolves that ambiguity at matched observation cost. Preserve all first-decision restrictions and compare to `switch` and `ungrouped`. Do not select another architecture on these test families. Visual scaling and MicroDuck stay conditional.
