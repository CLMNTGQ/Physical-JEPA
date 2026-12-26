# Can shrinkage recover the sensor effect?

26 December 2026 · Post hoc development diagnostic · Written after the [unscaled result](switch.md) and before calculating any calibrated scores

The measured cross-product suggests excessive variation in the forecast. A single scalar might reduce this variation equally well for a direct fit or a model that omits the JEPA predictor term. This diagnostic leaves the original failure in force.

Keep families 320–335 opposite 336–351. Hold out each of the three loads in turn. Within the fitting block only, split the 16 families into its first and last eight. Fit on one half and one of the two remaining loads, predict the other half and remaining load, and exchange both assignments. Thus four inner folds cover all 16 fitting families and both eligible loads exactly once. No evaluation family or evaluation load appears anywhere in calibration. The five original neural exports predate the exclusions. Keep them frozen.

For each outer fold, seed and method, pool out-of-fold sensor forecasts at 1,600 ms on the 14 changes, all 20 standardized channels, all tiles including A/A and both starts. Let p and y be predicted and measured changes of the switch effect between floors. Set the multiplier to the inner product of p and y divided by the squared norm of p, clipped to [0,1]. Use zero if the denominator is zero. Apply it to the outer forecast's deviation from the training mean switch response on every channel, including XY and the 1,400 ms diagnostic. Retain the same ordinary XY baseline. Reuse identical controls, summaries and family intervals. Release each inner fold's numerator and denominator.

Stop unless the calibrated repeatable correction improves pooled 1,600 ms RMSE and both family blocks against zero, calibrated variance, direct, full, turn, frozen approximation and the correction omitting the JEPA predictor term. Also require ordinary XY RMSE no higher than the unscaled frozen approximation. Even a pass is exploratory. No parameter tuning, new split search, transfer, confirmation or neural training.
