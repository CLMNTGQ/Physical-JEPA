# Compress the response to a range of possible partners

Exploratory design, 30 December 2026. The earlier linear and common-response results are already exposed. The first map worked locally but could damage the mobile panel. Estimating the mass anew after decompression made estimates disagree across supports. Keep both failures. The new question concerns the **support encoder**. Can we retain more of the physically composed predictor by transforming the response before spending any bits?

## One change at a time

Keep the existing 16- and 32-bit body packets and their original training-only ratio proxy. Keep all models, both panels, two blocks, six fits, the same donors and targets. Evaluate the original use of the learned predictor, the previous decoded-history operator, and a different way to spend the same support budget. The body estimate is identical across the two operator conditions. Record the full-precision operator as the reference for compression error. Comparing with the original learned predictor includes a new physical readout. Restrict conclusions to 200 ms.

For one uncompressed support context use the same training-only linear reader as before, or the two sensor traces directly in the sensor arm. Compute a single unit-speed response by least squares over both launches. Apply the same causal operator at 17 equally spaced ratios in [0.5, 1.5]. Record the displacement per unit launch speed at 200 ms. All anchors are shared. No query mass, body trace or target interaction enters this calculation. Store only B bits. Interpolate the reconstructed curve linearly at the body proxy, then scale by the requested speed. The curve implicitly assumes linear speed scaling, which can fail beyond a spring threshold.

Let M be the matrix of training response curves centered across supports. Let P subtract the mean within each curve. Compare ordinary principal components with those of M times W where W = I + (sqrt(1+γ) − 1)P and γ = ||M||² / ||MP||². This gives equal total training weight to forecast and centered-response variation. Use the existing variance-based allocation and scalar quantizer on the transformed features. Invert W after decompression. No optimization on exposed outcomes.

## Checks and boundaries

The primary comparison uses the weighted curve at 16 bits versus the same JEPA contexts reopened by the linear rule. Require less error on the donor-induced change and no increase in endpoint RMSE in both blocks on both panels to recommend it broadly. Also report both linear laws, the threshold law, both ordinary and weighted curves, and all controls. Compare to the full-precision operator output and to truth separately. To attribute an effect to JEPA, require a 5% gain over all other representations including raw sensors in each block on both panels. A benefit on exposed strata is descriptive. No tuning or selection of a favorable subset.

Add a separately labeled calibration control using the existing four-equation reference catalogue on the **body alone**. Send its mass estimate in B bits using [0.55, 1.45] and the existing 24-bit precision cap. Use the same support packet. This structural prior includes the mobile reference equation. It diagnoses whether the body estimator limits performance. It cannot support a claim about a predictor trained only on data. No evaluator label enters a message.

### After scoring · isolate message fidelity from mass estimation

A lower physical error can hide a coding error that happens to compensate a poor mass estimate. Compare all 17 shared anchors for every support to the full-precision operator on that same support. Remove the body estimator and hold the readout fixed. Compare the original compressed histories, ordinary curves and weighted curves. The means of squared errors over anchors measure consistency with the model. Centered error times √2 gives the RMS discrepancy on the difference between two uniformly sampled, independently drawn anchors. This diagnostic is conditional on the operator. It cannot establish physical correctness or evaluate masses away from the anchor grid.
