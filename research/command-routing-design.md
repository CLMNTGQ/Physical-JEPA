# Does the command input of the predictor help?

28 December 2026 · Development design fixed before evaluating the interventions · [Historical score already known](action-contrasts.md)

The five archived paired-JEPA exports were selected because they implement the paired EMA objective and have frozen readers. Their aggregate physical failure is known. This follow-up isolates a narrower question. Does providing the correct candidate action to the **predictor** improve the signed change in the gap between two actions when the reader already knows the action? An action-specific reader can produce different answers from one common code.

## Intervention

Keep the historical 32 development families 320–351, three payloads, twelve tiles including A/A, two launches, eight constant commands and 1,600 ms endpoint. Hold legal source histories, executed source commands, encoder, context and all trained parameters fixed. Use every fit 62181–62185. There is no fitting, validation choice, physical rerun or selection among offsets.

Let z(h,a) be the predicted future code and W(a) the linear part of its XY reader. Hold the nominal command response fixed by subtracting z(0,a) at zero standardized source sensors with source commands retained. Route only the residual r(h,a) = z(h,a) − z(0,a). Always add the original z(0,a) W(a) and command intercept back for ordinary positions. This arbitrary nominal history cancels from each signed tile comparison, up to float rounding. It is not a physical control.

1. Reproduce the intact model and all original scores. Keep the same direct XY, ridge and zero change controls. Zero supplies no absolute XY.
2. Keep W(a) fixed and give the predictor each of the seven other commands by cyclically shifting the eight labels. Shift the nominal codes along with the actual codes before subtracting. Check equivalence against actual changes of candidate input. Average squared losses over all seven shifts. Also test the mean residual across all eight actions, which removes action variation without introducing a wrong assignment.
3. Separately average the reader matrices while keeping the predictor intact, then average both. The latter must erase command gaps in signed effect. Averaging a matrix changes its scale and may make an incompatible readout. Neither average is a newly trained baseline.
4. Predict before opening the verified future cache. Compare code differences against the corresponding frozen EMA teacher for each fit. Retain the previous zero-change reference, all four code contrasts and individual shifts. Do not select on latent gain.

## Decision

Use the original signed forward effect A minus B, its mean across commands, changes of all 28 pairwise command gaps, the 120 g minus 15 g gap change, and the original ordinary XY weighting. Report mm RMSE averaged after taking one root per fit. Use mean squared errors for comparisons. Average fits and all observations within each family, then take paired 95% percentile intervals over 5,000 fixed family resamples. Report both contiguous 16-family blocks. These intervals are descriptive after reuse of the archive.

For incremental evidence in the predictor require lower action-gap error than **both** the averaged predictor and the pooled incorrect commands in both blocks, with positive pooled lower bounds on their MSE minus intact MSE. Failure of either comparison rejects the proposed attribution here. To claim a competitive physical forecast also require the same improvement on signed effect and action gaps against zero, ridge and direct XY without worse ordinary XY than direct XY. No substitution of latent gains or secondary contrasts. Regardless of outcome, this archive cannot qualify a simulator, identify a material property in isolation, certify a policy or authorize training.
