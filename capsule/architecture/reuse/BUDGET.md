# Can a shared set of products help at fixed coefficient count?

Exploratory follow-up fixed after [the parity design check](COVERAGE.md) and its [result](coverage.json), before fitting any budget-limited dictionary. The degree-four comparison used 386 coefficients against 256 for the ordinary quadratic reader. All models and grids have appeared in earlier work. This is a new fit to frozen networks and no independent physical validation.

## Data

Keep all five-bit packets fixed, body always keeps six, support keeps five for positive sign one and six otherwise. The new comparison applies this same rule everywhere, including the fixed control. Use full packet parity, 512 fitting pairs per radius and speed, four completions per pair, and 512 disjoint scoring pairs. Use the same packets and split across all nine settings. Fit raw scalar predictions at 200 ms. Score signed and double changes within the two held rectangles as in the design check. No held outcomes, including alternative completions, enter a fit. The choice of writer was made on a previously exposed predictor. Results cannot change the prior writer verdict.

Report the original quantized pilot and unquantized pilot separately. Compare the five additional unquantized difference-loss fits, seeds 1802–1806, and the 30 controls in [the registry](registry.json). Target each model's own output. Reuse the verified training cache. No new integrations, network training, policy tuning or search over budgets.

## Readers

Use sign products including the constant. Order $(i,j)$ uses $i$ body and $j$ support signs. All candidates have total degree at most four, so on this split their columns are orthogonal with equal norms. Fit each coefficient by its empirical inner product with the packet means. Keep one shared support across all settings of a model. Store coefficients in float32 and accumulate predictions in float64. No weight sharing across settings other than the choice of features.

- **Quadratic** uses 256 products with both orders at most two.
- **Exchange** replaces all 100 terms of order $(2,2)$ with the 100 terms of orders $(1,3)$ and $(3,1)$. This tests a fixed redistribution of the same number of coefficients.
- **Total four** uses all 386 terms. It is the larger reference.
- **Select 100** keeps the 156 products common to quadratic and exchange. Select 100 of the remaining 230 products of total degree at most four by summed squared calibration coefficients over the nine settings. Give body-only products zero score because they cancel in signed support changes. Break ties in the published product order. The 230-bit selection mask is an additional shared cost.
- **Select 99** applies the same rule with one fewer coefficient per setting. The saved nine float32 values cover a single 230-bit mask rounded to 29 bytes. Compare total coefficient and mask storage against the quadratic reader. Count feature evaluations and fitting work separately.
- **Copy 99** applies the mask selected by the unquantized pilot to the five additional fits. Only coefficient values are recalibrated. All other masks are selected within each model. Do not treat successful refitting as successful mask transfer.

## Decision

Compare each variant against the quadratic control. Report every setting, equal-weight pooled RMSE, seed-level reductions and wins on both scores. For this development test call a direction promising only if it reduces signed RMSE by at least 5% pooled, improves on at least four of the five additional fits and does not increase pooled double-change RMSE. The primary storage comparison is Select 99. Report the 386-term reference and all failures even if another method wins. Such a result would concern dictionary allocation on exposed models. If shared across direct predictors it cannot identify any benefit from JEPA training. Test the frozen masks on independent data before drawing a general conclusion.
