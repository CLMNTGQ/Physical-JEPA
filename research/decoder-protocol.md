# Can the first-decision reversal survive a flexible cost readout?

Prospective project checkpoint, 16 December 2026. This is a timestamped internal design, not an external preregistration. The original observation and six-week outline preceded this checkpoint. This file fixes the operational choices for a CPU study before the new decoder evaluation or any new training. The primary endpoint of the original study remains unchanged.

## P0. Replay, no new claim

Reuse the [archived simulations](mechanical-protocol.md) and five scalar replicated JEPA fits. Require the exact and learned affine control scores to reproduce the [prior table](../results/substitution.csv). Refit decoders on the same 128 readout groups for both types of forecast. Contrast holding the learned decoder fixed with allowing recalibration. Include an affine map, all linear and quadratic terms with ridge, and nonlinear Gaussian radial basis features with ridge. The first two use penalty 0.001 on standardized columns. For the third, use 96 landmarks sampled from the readout inputs, widths 0.5 or 1.5 times the square root of dimension on standardized inputs, penalties 0.0001 or 0.01, selecting the smallest development regret for each input type. A readout sees the latent alone with no plan or history shortcut. The original test is retrospective.

## P1. Same mechanics, new groups and training seeds

Generate fresh training, readout, development and test populations with seeds 72001 through 72004, adding 100000 for stance, of sizes 512, 128, 192 and 768 groups. Preserve the deterministic mechanics, marker process and input shapes. Use paired initialization indices 0 through 11, starting at torch seed 18000. Group and seed budgets are fixed by compute. Inference draws no companion recording. Never tune on the new test.

Use the replicated loss with width 1, 8 and 32. Extend the original training recipe with minibatch Cholesky whitening for multiple coordinates and a ridge of 0.0001 on the normalized covariance. Report effective ranks. Also test a temporal predictor and masking the nuisance channels, each separately at width 8. Track parameter counts and update budgets. For a deployable control, freeze the target after 400 initial steps. Refine only the predictor for 200 more steps by supervised latent prediction on the same training groups. The deployable comparison uses the base cost decoder. Score latent prediction error against the conditional mean separately. Keep every seed even if refinement hurts fidelity.

### Primary decision

For each domain and width use the nonlinear readout fitted separately on learned and oracle forecasts. Compare **oracle minus learned** regret, averaging both recordings and both references inside each group. The oracle integrates the eight future sign outcomes on the simulator trace. This diagnostic is privileged. It cannot be used to select plans before acting. An increase means substitution hurt. Check concentration by deleting the 1% of groups with the largest absolute seed-averaged effect, and count and cost the newly wrong and corrected decisions.

Use 10000 paired bootstrap draws resampling groups and initialization indices independently. For the four primary domain-by-width contrasts at 8 and 32 use two-sided 98.75% percentile intervals (Bonferroni family level 5%). The reference pattern is positive for stance and negative for grasp. A positive lower bound in stance at either width advances the costly-reversal hypothesis at that width. The opposite sign in grasp is a distinct check. If zero remains plausible, label the estimate inconclusive. A wide interval is not evidence that the effect disappears. Scalar and architectural controls are descriptive. All intervals condition on the data used to train and calibrate.

## Next decision

A further study may test a selector using multiple compatible history paths only if there is actionable variation between two deployable predictors. Assess headroom first, using a perfect chooser on development groups and a margin of 5% of random development regret. Distinguish benefits over a fixed predictor from benefits over direct cost and trajectory controls. Do not fit or promote a selector when even perfect selection cannot meet the margin. Further tests outside a passed condition are exploratory. Use independent physical families for transfer and separate protocol checkpoints. Keep the hardware study conditional on a reproducible effect.
