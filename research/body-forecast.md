# Predicting a different movement before it starts

28 December 2026 · [Protocol](body-forecast-design.md) · [Code](../sweep/body_forecast.py) · [All scores](../sweep/body_forecast/rmse_mrad.csv) · [Individual squared errors](../sweep/body_forecast/errors_mrad2.csv)

**Reading a load and predicting its effect under another command give different results.** A simple posture projection passes two of the four primary comparisons at 200 ms. The full history passes the same two. Neither passes any of the four secondary comparisons at 400 ms. These are engineering diagnostics on rigid ground. The primary study still concerns the signed displacement caused by changing the floor.

## What is available before movement B?

After the [recognition test](body-sensors.md), we reversed the question. Observe movement A under the query load for 200 ms. Can a method forecast the 14 joint angles under movement B without seeing B on that body?

Use an independent reference start with A and B at zero and one other load. A simple method measures where the observed posture falls along the line between the two A templates. It applies the same fraction to the B templates. An alternative computes the fraction from all ten joint readings. A third method adds the raw 200 ms posture difference under A to the unloaded B posture. No target measurement enters the forecast. An evaluator-only calculation substitutes the known mass ratio for the fraction.

The observed start, the paired calibration start and the start used for scoring are all distinct. The scoring step also differs from the reference step. There are 12 dependent comparisons per cell. The 35 g query uses 95 g for calibration. The 95 g query uses 35 g, so the projection must extrapolate. The finite reference selection indirectly identifies the complementary load. No method is fitted. The calculation grants ordered templates and paired calibration walks, which limits its interpretation.

## How well does the response transfer?

RMSE in milliradians per joint at 200 ms. The best blind comparator is the lowest pooled error among the empty, midpoint and calibration postures. It is an evaluator benchmark. The screen also requires a gain over direct copying and a gain over that blind comparator for every held start separately.

| A → B | Query | Best blind | Copy | Posture | History | Known mass | Both projections pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Turn → arc | 35 g | 7.60 | 7.84 | 7.49 | 7.57 | 7.31 | Yes |
| Turn → arc | 95 g | 11.00 | 10.48 | 10.62 | 10.57 | 11.43 | No |
| Arc → turn | 35 g | 3.56 | 7.73 | 3.73 | 3.88 | 3.61 | No |
| Arc → turn | 95 g | 5.81 | 10.43 | 4.63 | 4.91 | 4.92 | Yes |

At 400 ms both projections fail the combined criterion in every cell. In the 95 g arc-to-turn case both beat the blind comparator across all starts, but copying gives 12.47 mrad against 14.05 for posture and 14.13 for history. Both evaluation times precede the earliest plate contact at 425 ms. A perfect mass label need not give the best linear prediction. This limits the linear response assumption and leaves open the role of launch variation.

## Decision

Retain single-posture projection, the blind controls and direct copying. Ten readings improve on the last posture in just one of four primary cells. No evidence here requires long memory, and no JEPA was evaluated. The candidate capability is to predict the change in response under a **different action** after separating body and support information. A more informative test needs independently repeatable action effects above step sensitivity. The [reference effects](https://github.com/CLMNTGQ/Demiurge/blob/main/BODY.md) do not yet meet that requirement. Keep training and the original signed-effect comparison closed.

Run `bash sweep/verify_body_forecast.sh ../Demiurge/results/body` from the repository root. Tests replace every held movement and unavailable observation with invalid values, check the constant and linear cases, and recompute the pooled errors.
