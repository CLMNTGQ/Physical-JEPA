# Does a change in evidence predict the right change in motion?

29 December 2026 · Cycle 23 development diagnostic for 5 January review · [Source revision](https://github.com/CLMNTGQ/Physical-JEPA/commit/6e9f957c0000e56e858e2e4032478c4a3dfbb886)

This is a decomposition of the earlier [exploratory threshold result](../research/mode-latent.md). Pooled scores are known. Before examining conditional results, freeze this question. Does changing the evidence of a threshold spring change the signed prediction by the right amount at each command? A simpler estimator may do just as well, and a response to a strong history may be harmful at a weak query.

## Data boundary

Reuse the 384 exposed families in the two original 192-family blocks. Each of five link modes reuses all families with the spring off and on. Match mass, support stiffness and relaxation, observation noise and command. The only input to each data-only forecast was the reference body history and one support history at 0.15 and 0.50 m/s and a command or output index. Verify frozen forecasts against the original per-fit hashes before scoring. Exclude rotated histories, known-law inverse results and every reader that saw a true future. No new fits, random draws or confirmation. No use of study 02 bits or post-correction actions.

For each family and fit, D = x(A) − x(B) at 200 ms. The evaluator computes Δ = D(on) − D(off) at each of 0.24, 0.42 and 0.60 m/s. Also score Δ(0.60) − Δ(0.24) to check command dependence. A predictor that gives the same shift to all three commands has zero response on that contrast.

## Checks and reporting

- Use every archived data-only forecast, including the fixed random teacher with a trained context encoder, plain JEPA, direct networks and both kernels. An untrained random encoder has no forecast head in the archive and is ineligible. Keep the zero-shift control.
- Verify that replacing weak source histories alone reproduces the off packet exactly and replacing only strong histories reproduces the on packet. This identity relies on paired identical noise. It implies zero and full forecast changes respectively for deterministic predictors. Cross-check against the earlier latent self, weak, strong and full swaps, by seed and block. The equality does not establish that the predictor ignores weak histories across families.
- Report RMS of truth, RMS of forecast change, mean signed error, and RMSE in mm. Average losses across the six frozen fits of each neural model, never average predictions before squaring. Retain the two blocks separately and report both combined. Require lower RMSE than zero in both blocks for useful response at a given mode and command. Compare with the fixed teacher, signed network, matched direct model and kernels in the same cells. Retain all cells, including near-zero effects. A negative comparison closes the corresponding broad claim. These descriptive comparisons cannot rescue the failed primary test.
