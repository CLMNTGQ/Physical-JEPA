# Can a sealed message decide which bit matters?

Development design · 31 December 2026 · Recorded before scoring the adaptive writers

## Claim and boundary

Learn a reusable writer whose last bit is chosen by the object itself. At a fixed rate, can this improve the signed support effects of a frozen network on later combinations? The simplest explanation is that one global omission suffices. A second possibility is that independent grouping by response similarity explains any gain. The stricter JEPA question asks whether using future embeddings to choose the packets beats directly using the target response.

Use the [existing pilot](../../shared.npz) and its exposed six-sign grids. No new sensor training, physical integration, test family or inference-time target observation. This is a finite compression problem on the frozen network. Its outputs include its errors. Reuse the original three radii (0.5, 1, 2) and three speeds (0.24, 0.42, 0.60 m/s). For every scored cell, fit each rule on the four cells sharing neither its speed nor its radius. Confirm that the old 32-bit packets of each role are disjoint between calibration and evaluation. The abstract six-sign alphabet recurs. The radius is a shared setting known to the original network's reader. It is unavailable to the writer. It would be extra information if it varied by object.

## Model and calibration

Each role sends five active bits in one zero-padded byte. Preserve its first four sign axes as a prefix. A fixed table of 16 switches per role selects the fifth or sixth input sign as the last transmitted bit. It is fixed before scoring and requires no object-specific flag. The two tables cost four shared bytes. Define the following arms before running.

- Drop the lowest-variance axis on both sides.
- Select a global pair of dropped axes from all 36 policies. Include minimum signed RMS and minimum worst signed error as separate controls.
- Optimize the two local switch tables independently from the response profiles, using the other role at full resolution.
- Optimize the switch tables jointly by exact minimization of squared signed error over the four calibration tables. Use the same class and algorithm for three targets. Compare scalar displacement at 200 ms, the full displacement trajectory and the learned future embedding. Concatenate equally weighted cells without normalizing away speed. Remove the support mean separately for each body, command, radius and output coordinate.
- As a more flexible control, group all 64 signs into 32 pairs independently per role by minimum-cost perfect matching of scalar response profiles. Report its larger shared memory. Use the one-sided optima to lower-bound achievable calibration error among balanced pairings.

All calibration criteria above use a reader that averages over four admissible completions. For squared signed error on these complete uniform grids this is an optimal reader for the chosen packets. Separately test a matched single-pass nonlinear reader that feeds each role's mean reconstructed input to the same frozen network once. Keep the chosen packets identical. No additional fitting.

## Evaluation and decisions

Evaluate all 64 by 64 pairs at each scored cell. The primary metric is RMSE in model mm of the signed displacement difference for an independent uniform support pair with replacement and the same body. Also record maximum absolute signed error, double-change RMSE, endpoint RMSE and full trajectory signed RMSE. Preserve every fold, including reversals. Summarize with the median of cell RMSEs and the ratio of pooled RMSEs (equal cell weights). These cells overlap. No confidence interval or significance claim.

- Advance adaptive writing over a global rule only if joint scalar beats global RMS on at least 7 of 9 cells with at least 5% lower pooled primary RMSE. Report whether the conclusion holds for the single-pass reader.
- Retain joint optimization as necessary only if it clears the same bar against independent switches. Otherwise prefer the simpler writer for this panel.
- Attribute an advantage to the learned embedding objective only if it clears that bar over direct scalar selection at matched width and reading cost, and report any loss of worst-case or double-change fidelity. A favorable result on this grid cannot establish a physical advantage.
- Distinguish loss from unknown reference conditions by bounding the effect of an unresolved multiplicative gain before a physical study. Never infer that amplitude ambiguity is established in the real rigs from this example.

The exhaustive search concerns the declared switch class. No claim follows about globally optimal five-bit encoders, learning a sensor encoder, a novel command for the original predictor or a new mechanical law.
