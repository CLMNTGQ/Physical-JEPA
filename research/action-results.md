# P0 and P1 · What can physical memory tell us before the first action?

18 December 2026 · [Direction A](direction-a.md) · [Prospective protocol and proof](https://github.com/CLMNTGQ/Physical-JEPA/blob/41aea5c71063cc52fc1a0d44374220dc5eb98dc5/research/action-limits.md) · [Research note](../paper/action-limits.tex) · [Reproduction](../experiments/observability/README.md) · [All tables](../results/observability)

**Decision.** Keep the action-specific lower bound, the matched experiment and the failure case. Close this setting for architecture development. The estimator that knows the mechanics leaves less than 1% of the original lateral ambiguity as mean squared error (MSE) when the second reference transfers. If either reference may be biased in the symmetric two-world construction, the data reveal the two possible futures without identifying which one is true. Neither outcome supports starting P2 on these families.

## P0. Same memory, different futures

On a planar platform, earlier movements reveal how a body responds on two reference surfaces. The first movement on the target surface is reserved for evaluation. Two equally likely physical worlds differ in the gain of the second actuator. One reference locally cancels this gain. Even with both command directions present somewhere in memory, the other reference may have experienced only an axial command. The [proof](action-limits.md) gives a collision of the **entire input**. Equality precedes any embedding or learned compression.

- In each of 1,024 families with full cancellation, the two signs give identical redundant histories and identical placebo histories. We check the positions, commands, tags, reset state, times and query menu with and without coupled noise. [Complete input fingerprints](../results/observability/inputs.csv) agree across signs in both layouts and differ after the informative exchange.
- The [axial future](../results/observability/actions.csv) is unchanged. The lateral and eight oblique futures differ in all 1,024 families, both on physical positions and after a frozen linear projection into two dimensions. The lateral MSE floor for identical histories is $4.08404\times10^{-4}$ in raw coordinates and $0.0767678$ in projected coordinates. This is the average squared distance of the two targets divided by four, per coordinate. An estimator with additional family uncertainty can do worse.
- Independently sampled goals lead to [different best commands](../results/observability/choice.csv) in 219 of 1,024 families (21.39%). The eight candidate actions are the original oblique commands. The two diagnostic actions are never options. The minimum expected excess cost at a collision, even given the unordered alternatives, is $9.0543\times10^{-5}$ averaged over all families. It is $4.2336\times10^{-4}$ among those with a different optimum. A switch of optimum is a property of the two worlds, not a measured improvement of a policy.

## P1. One lateral response moves to a different physical reference

The [simulation](../experiments/observability/design.py) uses 1,024 matched families, seed 618230, both signs, 12 physical conditions, three layouts and two noise levels. Each history has 18 commands and 144 observations of 2D position. In the informative history one lateral command on a repeated reference trades places with a negative axial command on a separate reference C. In the placebo only axial commands trade places. We simulate the new responses. We match the multiset of commands, noise by slot, initial state, sample times, goals and target futures. Renamings and route order vary across families.

The [physical estimator](../experiments/observability/controls.py) knows the equation of motion. It inverts the sensor traces to estimate drive vectors, then transports them through the middle and terminal observations. It uses C for lateral transfer whenever possible. This preference embodies an assumption about reliability. The estimator receives no sign, reliability label, family parameter, goal or target transition. The noise standard deviation is 3.5% of the frozen reference scale. With $c=1$ and C reliable, [scores](../results/observability/scores.csv) are as follows.

| Noisy history | Raw lateral MSE × 10⁶ | Latent lateral MSE × 10³ | Raw axial MSE × 10⁶ | Raw oblique MSE × 10⁶ | First-plan regret × 10⁶ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Redundant | 414.738 | 77.971 | 1.369 | 211.071 | 97.790 |
| Informative | 3.894 | 0.731 | 1.369 | 2.636 | 1.309 |
| Placebo | 414.738 | 77.971 | 1.367 | 211.072 | 97.615 |

The exchange reduces raw lateral MSE by 99.06%, oblique MSE by 98.75% and regret by 98.66% relative to the redundant history. The [paired difference](../results/observability/effects.csv) in raw lateral MSE is $410.84\times10^{-6}$ with descriptive 95% interval $[395.97,425.72]\times10^{-6}$. The axial forecasts are identical by construction for the informative exchange. The placebo has exactly zero lateral effect and a small change in axial noise. With no noise the informative lateral MSE is $1.07\times10^{-22}$. These are results for a physical calculation with access to the law. No candidate JEPA was trained or evaluated here.

The uncertainty calculation is continuous near exact cancellation. An [oracle](../results/observability/bounds.csv) given the two noiseless histories and independent Gaussian sensor noise has mean sign error 0.13%, 3.47%, 33.67% and 50% for redundant histories at 90%, 95%, 99% and 100% cancellation. This oracle has privileged alternatives. Distinguishability of two fixed worlds does not guarantee identification among arbitrary physical families.

## When the reference is unreliable

The table gives raw lateral MSE × 10⁶ on the noisy informative layout. The estimator using shared paths sees only one lateral reading after the exchange. The averaging rule takes the mean of the two available trajectory forecasts.

| Condition | Prefer C | Shared only | Average |
| --- | ---: | ---: | ---: |
| Neither reference biased | 3.89 | 3.78 | 1.96 |
| Shared pair fully compensated | 3.89 | 416.28 | 104.91 |
| Shared compensation uniform in [0,1] | 3.89 | 149.78 | 38.31 |
| C fully compensated | 416.45 | 3.78 | 105.07 |
| Exactly one reliable reference, unknown which | 819.64 | 818.85 | 410.36 |
| Change confined to target | 416.45 | 416.28 | 414.59 |

Three contrasts delimit the conclusion.

1. **A graph can describe coverage.** The rule requiring one lateral source is positive in every history. Requiring two distinct lateral sources is positive for every informative history and negative otherwise. The latter rule tracks the layout in the fully compensated, reliable-C setting. It fails on informative histories with unknown reliability or a hidden target-only effect and misses the uncompensated redundant case. Both rules have identical inputs across regimes. Neither is a continuous forecast.
2. **A physically separate surface can be wrong.** If the bias is on C, the same preference raises the noisy raw error from 1.99 to 416.45 in the table units. When neither reference is biased, averaging is effective. An architecture cannot count a privileged choice of clean reference as a learned ability.
3. **A set of futures can be identifiable while its realized member remains unknown.** When each world has exactly one biased reference, the two observed responses are compatible with two assignments of reliability. Averaging the two informative predictions reaches the raw and latent floors without noise. With noise, the mean has slightly more error than the floor. When only the target changes, collecting a second reference still cannot reveal the sign. In both impossible controls the predicted twin difference is exactly zero for all estimators and layouts. Changes in average error from estimating a midpoint more accurately do not demonstrate sign information.

An additional check after the pilot uses only the last positions to reconstruct two alternatives under the assumed one-clean-reference law. In the noiseless informative case, their maximum coordinate error after matching is below $1.8\times10^{-11}$. Minimizing the **average of their costs** reaches the two-world regret floor in all families. The point predictor that scores their average trajectory instead has mean regret $9.3974\times10^{-5}$. The difference is the action-dependent variance omitted by a midpoint forecast. This check exploits the assumed family structure and is separate from the three prespecified point forecasts.

## Verification and decision

- The [audit](../experiments/observability/verify.py) integrates scalar speeds independently of the vector update. The largest position difference checked is $8.89\times10^{-16}$ or less. It also checks the frozen projection, permutation invariance, the posterior integral and the lower bounds. Two executions in separate directories reproduced all seven final CSVs byte for byte. They used the same families and machine.
- [Half the simulation step](../results/observability/integration.csv) changes the number of different optima from 219 to 216. The estimator keeps its original integration step to expose discretization error. The small nonzero noiseless error under this mismatch is reported. The ratio of noisy informative lateral MSE to the corresponding collision floor moves from 0.954% to 0.986% in physical coordinates and from 0.952% to 0.978% in latent coordinates.
- The 5% threshold is a practical pilot decision fixed before simulation, applied to the ratio of means in both spaces. Both ratios pass the stopping criterion. It bounds possible improvement in these particular MSEs, without bounding every possible score for a distribution. All intervals use the physical family as the unit and average over twin signs first. Sweeps and reruns do not add independent families.

**Next test within direction A, conditional on a separate protocol.** Can a world model infer which interaction transfers from a physical cue in an earlier trace? Keep action counts, surface identities and connectivity matched. Vary whether the early motion before sliding predicts a later loss of traction across new families. Compare with a control that breaks the cue–slip relation at fixed marginals. Check a physical residual rule and a direct trajectory model first. Only proceed to a new learned memory if the cue changes the identifiable futures and a gap survives strong controls with identical inputs. Keep the unobserved pair untouched. This pilot establishes no general novelty, benchmark superiority, hardware result or conference readiness.
