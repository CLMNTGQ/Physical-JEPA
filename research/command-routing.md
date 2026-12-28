# Does the JEPA need the right command to predict a physical change?

28 December 2026 · Historical development data · [Design before intervention scores](command-routing-design.md) · [Code](../sweep/command_routing.py) · [Scores and intervals](../sweep/routing/summary.csv) · [Individual fits](../sweep/routing/fits.csv)

**The command helps predict a small part of the learned future. Its contribution to predicting changes in travel remains unresolved.** A mean predicted change, passed to eight different position readers, produces almost the same amount of variation between commands as the intact JEPA. Seeing different outputs for different actions is insufficient evidence that the predictor knows which movement a floor change will affect more.

## Two places where the model sees the command

The [frozen model](jepa-architecture.md) receives 18 walks from other body–floor combinations. Each walk supplies eight samples at 5 Hz of angular velocity, acceleration and joint positions. The source commands 5 and 2 stay known. The candidate action enters the predictor, then selects one of eight linear readers trained on actual future embeddings and position labels. No scored body–floor trajectory, pose, load label or tile identifier enters the forecast. All candidate tiles are predicted independently.

We kept all five paired-JEPA exports because they implement the paired EMA objective and have archived readers. Their [aggregate failure](action-contrasts.md) was already known. We replaced the predictor's candidate input with each wrong command, holding the reader fixed. Seven cyclic shifts cover every wrong assignment once per action. We also averaged either the predictor responses, the reader matrices or both. No weights, reader or thresholds were fitted.

For signed travel changes, an intact prediction is the difference of the two predicted codes multiplied by the reader of the selected command, then rescaled to mm. A predictor averaged over commands supplies the **same code difference** to each reader. For ordinary XY we preserve each command's nominal endpoint at zero standardized source sensors, as specified in the design. This artificial anchor cancels from signed differences. Ordinary XY under each intervention can depend on it. Averaging readers can also suppress the response simply through cancellation.

## What survives in physical units?

RMSE in mm at 1,600 ms. Effect is forward travel on A minus B. Common is its mean over the eight commands. Gap is the change in relative travel for all 28 command pairs. Load is that gap at 120 g minus the same gap at 15 g. XY gives equal weight to the two endpoints of every comparison. The last column measures predicted variation, independent of accuracy.

| Forecast | Effect | Common | Gap | Load | XY | Predicted gap RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero change | 4.133 | 2.313 | 5.179 | 5.165 | — | 0.000 |
| Ridge | 3.979 | 1.505 | 5.569 | 5.165 | 9.252 | 3.470 |
| Direct XY | 3.744 | 1.546 | 5.156 | 5.169 | 8.954 | 0.281 |
| Intact paired JEPA | 4.150 | 2.262 | 5.260 | 5.227 | 9.994 | 0.695 |
| Wrong predictor command | 4.153 | 2.255 | 5.271 | 5.208 | 10.322 | 0.733 |
| Mean predictor | 4.149 | 2.254 | 5.264 | 5.206 | 10.141 | 0.689 |
| Mean reader | 4.099 | 2.254 | 5.175 | 5.166 | 11.112 | 0.074 |
| Both averaged | 4.101 | 2.254 | 5.179 | 5.165 | 11.092 | <0.001 |

All 32 exposed families, 15, 67.5 and 120 g loads, 12 tile pairs including A/A, both launches and all commands remain in scope. RMSE averages the roots taken separately per fit. Wrong commands pool squared errors over shifts before taking roots. The controls have the same source observations. The training targets differ. Ridge used full trajectory labels, direct XY used position gradients, and the JEPA used sensor futures plus separately supervised readers. The [stronger supervised kernel](response.md) reached 3.512 mm on the effect with a different development calibration budget. It has no ordinary endpoint prediction here.

The gain is comparator MSE minus intact MSE in mm². Positive values favor the intact predictor. The paired 95% percentile intervals resample families 5,000 times after averaging over fits. They describe this reused development set without simultaneous coverage.

| Gap comparator | Families 320–335 | Families 336–351 | Overall gain | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Mean predictor | +0.270 | −0.186 | +0.042 | [−0.157, +0.244] |
| Wrong predictor command | +0.389 | −0.159 | +0.115 | [−0.126, +0.369] |
| Zero change | −1.272 | −0.426 | −0.849 | [−1.463, −0.317] |
| Direct XY | −1.357 | −0.829 | −1.093 | [−1.639, −0.599] |

**Both attribution comparisons fail.** The point gains reverse between blocks. In a [post hoc check](../sweep/routing/patterns.csv), the cosine between intact and mean-predictor gap forecasts averaged 0.948 across fits. The two predictions are similar even in direction. This is a comparison between predictions, independent of the observed gaps. The lower effect error of the averaged reader comes with worse ordinary XY and still trails direct XY on the primary effect.

## Before the reader

Against predicting zero change, the correct command reduces the [teacher's gap MSE](../sweep/routing/latent.csv) by **0.810%** on average. All five fits have positive point gains. The mean predictor gives zero gain by construction and the seven shifts average −0.489%. Each fit is scored against its own frozen teacher before averaging the fractions. This small signal is specific to a learned coordinate system. There is no demonstrated gain in the physical comparison.

## Decision and next falsifier

Keep the command intervention for a future qualified test. Retain the direct controls. Stop using response variation alone to argue that the predictor has learned action-dependent mechanics. These historical 5 Hz records have a [motor friction indexing error](../sweep/MOTOR-AUDIT.md). They cannot isolate a spring effect, stand in for corrected 50 Hz histories or show that a new model would fail.

A challenge for Probe-or-Step follows directly. Of its historical 16 prefix and suffix combinations, only two unchanged continuations match these forecasts. The [separate switch experiment](switch.md) used 60 + 20 ticks. Require action sequences matching the new 50 + 70 timing and a same-menu comparison against information available before motion. A gain that disappears after conditioning on the launch observation cannot establish value from a paid step. No policy result follows here.

At the **29 December 2026** review, retain the two independent command controls. On **2 January 2027**, require qualified walking and separate branch and reference checks. On **5 January**, if released, test whether the signed difference between the straight and turning responses changes with load beyond numerical and launch variation. An effect that persists with the additional spring disabled weakens the spring explanation. On **12 January**, decide separately on the representation and sensing studies. Training, transfer and confirmation remain closed.

## Reproduction

From the repository root with Python 3.12.16, NumPy 2.3.5 and PyTorch 2.8 CPU, run `bash sweep/verify_command_routing.sh` for the physical comparison. Add `--cache "$CACHE"` to reproduce the latent table from the [verified historical futures](readout.md). The script checks the original weights and scores, runs [six tests](../sweep/test_command_routing.py), replays all interventions and compares CSVs byte for byte. Historical future files are needed only for the teacher diagnostic.
