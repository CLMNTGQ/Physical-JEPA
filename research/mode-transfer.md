# Does JEPA learn the effect of releasing a second mass?

29 December 2026 · Development replication · [Design](../mode_test/DESIGN.md) · [Representation tests](mode-latent.md) · [Reproduction](../mode_test/README.md)

**The candidate fails the two primary comparisons.** It improves on plain JEPA, the fixed target and matched direct trajectory prediction. Simpler methods still give lower error. The physical response to unlocking a second mass is poorly predicted even when the endpoint score looks favorable.

## What was measured

The signed effect D is displacement on support A minus displacement on B under the same command. Each forecast uses two body histories on a reference support and two histories of one support with a reference mass. There is no experience with the target pair. A and B share the body evidence. The two primary panels reuse the same 384 high-mass, high-stiffness families, split into two blocks. All six seeds used the same 1,152 fresh training families and 450 updates. The two-mass law is absent from training. Predictions come from a vectorized guide checked against [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/mode_test/README.md).

### Signed effect at 200 ms

Root mean square error in mm, pooled over commands, fits and families. Lower is better. The primary rule requires at least 5% improvement over each data-only alternative on both panels, with block and interval checks.

| Predictor | Mixed single mass | Nominal mobile mass |
| --- | ---: | ---: |
| Difference-loss JEPA | 1.497 | 1.115 |
| Ordinary JEPA | 1.970 | 1.663 |
| Fixed teacher, trained context | 4.490 | 2.120 |
| Direct trajectory, matched losses | 1.906 | 1.732 |
| Direct trajectory | 2.520 | 2.056 |
| Direct signed effect only | 1.442 | **0.701** |
| Gaussian kernel | **0.875** | 1.347 |
| Signed kernel | 1.921 | 1.341 |
| Known-law inverse, privileged | 0.025 | 0.022 |

On the mixed panel kernel MSE minus JEPA MSE was −1.474 mm² (paired 95% interval −1.723 to −1.242). On the mobile panel the same comparison favored JEPA by 0.570 mm² (0.494 to 0.652), but the signed network minus JEPA was −0.752 mm² (−0.847 to −0.660). Both decisive losses held on both blocks and after leaving out any one fit. The intervals resample paired families within blocks after averaging seeds. They do not measure uncertainty over new training sets. The signed network predicts a single time and cannot support a trajectory claim. The inverse receives the correct mechanism and estimates mass, stiffness and relaxation from noisy observations.

[All scores and input controls](../mode_test/results/summary.csv) · [Paired contrasts](../mode_test/results/contrasts.csv) · [Per-fit scores](../mode_test/results/fits.csv)

## Does the gain track the physics?

Switch from locked to mobile with exactly the same local spring and damping. Predict the resulting change in D. The zero row assumes the effect stays the same when the link is released. It allows D itself to be nonzero.

| RMSE of change in D (mm) | Threshold off | Threshold on |
| --- | ---: | ---: |
| Difference-loss JEPA | 1.151 | 0.663 |
| Zero change | 0.616 | 0.402 |
| Direct trajectory, matched losses | 1.124 | 0.507 |
| Direct signed effect | 0.663 | 0.379 |
| Kernel | 1.259 | 0.925 |
| Signed kernel | 0.379 | 0.493 |

The JEPA advantage over the ordinary kernel shrinks on release by 2.131 and 1.668 mm² respectively. It also shrinks against the matched direct trajectory predictor. Both mechanism requirements fail. [All matched changes](../mode_test/results/change.csv) include removal of the link as a separate reference.

### How a good endpoint can hide a poor prediction of change

An exploratory decomposition helps explain the strongest secondary result. With the 35 N/m secondary spring and the threshold enabled, JEPA scores 0.859 mm against 1.270 for the direct signed network. Yet on the change from locked, the respective errors are 1.014 and 0.607 mm, with 0.492 for zero change.

Let e be the error on locked D and d the error in the predicted change. Mobile MSE equals E[e²] + E[d²] + 2E[ed]. For JEPA the three terms are 2.886 + 1.027 − 3.176 ≈ 0.738 mm² with rounding. The signed network gives 0.908 + 0.369 + 0.337 ≈ 1.614 mm². Errors partially cancel for JEPA. This accounting identity does not identify a learned mechanism. Reproduce the cross term by subtracting the first two squared RMSEs from mobile MSE in the tables above.

### Timing and scope

With the nominal mobile mass, the JEPA beats the kernel over 160–240 ms (1.054 vs 1.223 mm) and loses over 20–500 ms (1.334 vs 1.298 mm). At the first peak, zero return, minimum and rebound, errors are 0.896, 0.991, 0.967 and 1.722 mm versus 0.128, 0.971, 1.134 and 2.174. All 1,152 family-command pairs contribute to each nominal event. Event times come from A in the evaluator. Changing secondary stiffness also changes amplitude. These comparisons cannot isolate phase alone.

[Time series](../mode_test/results/curves.csv) · [Event coverage](../mode_test/results/phase.csv) · [Numerical refinement](../mode_test/results/numerics.csv)

**Decision.** Close the general superiority and coupling claims. The learned teacher helps within this architecture. The evidence supports neither special access to a physical variable nor a robot application. The [active plan](../nextstep.md) separates any future falsification test from this completed comparison.
