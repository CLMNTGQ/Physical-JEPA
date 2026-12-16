# Development checkpoint for the width experiment

The protocol was [fixed here](https://github.com/CLMNTGQ/Physical-JEPA/commit/9535bae918ac4bc1c28be75870a7e57cf3a07169) before replay, training or development. No fresh test arrays have yet been generated.

In the archived scalar simulations a separately fitted nonlinear decoder still gives higher mean stance regret with exact forecasts (0.023940 vs 0.019108). All original affine controls were reproduced. The [archive](../results/v2/archive_fits.csv) had already informed the question.

On the new development split, a refined predictor at width eight reduces mean latent error and increases decision regret under the initial radial basis readout. Keeping that readout after refinement may introduce a distribution mismatch. We therefore add **one secondary analysis after development**. Repeat readout calibration on refined latent predictions, reusing exactly the 128 readout groups and the original development selection procedure. Compare both variants to the initial predictor. Report all three readouts. This adds no training data or change to the primary refitted-oracle comparison.

Both width-eight models already have very low development regret with flexible readouts. The estimated gain available to a perfect selector on one history is small. This motivates testing the upper bound explicitly with coherent alternative histories. The two mechanical pilots cannot establish generality. Subsequent work beyond these controls will be labeled exploratory unless a separate test is locked beforehand.
