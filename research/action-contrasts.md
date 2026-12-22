# Does the JEPA predict how a floor changes the gap between actions?

23 December 2026 · Development only · [Design before scoring](action-contrasts-design.md) · [Code](../sweep/action_contrasts.py) · [All results](../sweep/action_contrasts)

## Verified progress

We can now separate a forecast that tracks the overall effect of a floor from one that predicts **which action changes more**. For the best endpoint model, direct XY, **96.52% of its reduction in squared floor-effect error comes from the shift shared by the eight commands**. It predicts some relative response too. Its error on changes in command gaps falls from 5.179 to 5.156 mm compared with always predicting zero change.

The paired JEPA recovers part of the shared shift. Relative to zero, its gain on the common component is 0.229 mm². Its loss on the action-dependent component after weighting is 0.372 mm². Together these explain the overall **loss of 0.143 mm²**. The hypothesis that the model already preserves useful relative changes despite its aggregate failure does not pass.

## Failures and limitations

- **The paired JEPA misses most of the response between actions.** Its error is 5.260 mm across all 28 pairs. It wins over zero in 3 of 36 settings, with no positive simultaneous lower bound. Four of its five fits lose to zero on the pooled comparison. The unpaired JEPA has a smaller error on this particular metric, even though its original floor-effect error is higher.
- **There is a limitation before the position reader.** The forecast's latent action-gap amplitude is only 5.40% of its EMA target's amplitude on average. This additional check is post hoc. A teacher with a noisy or unpredictable target could also produce attenuation.
- **Load dependence remains unresolved.** No model clears a positive pooled lower bound against zero for the additional difference between 120 g and 15 g. Even the measured differences vary substantially with the launch.
- **The decision interface is incomplete.** Of two prefixes × eight suffixes in the historical decision bank, only the two unchanged continuations have a matching constant command throughout. Their positions match exactly on all 2,304 world starts. No switch after a common prefix is forecast. An action contrast here cannot tell the robot which correction to choose after a probe.

## Four questions for the same fixed predictions

For command $a$, define $d_a=x_{A,a}-x_{B,a}$, with terminal forward position $x$ in mm at 1.6 s. The common shift is the mean of $d_a$ over the eight commands. The action gap is $g_{ab}=d_a-d_b$. The load interaction is $g_{ab}(120\,\mathrm{g})-g_{ab}(15\,\mathrm{g})$.

| Forecast | Floor effect | Common shift | Action gap | Load interaction |
| --- | ---: | ---: | ---: | ---: |
| Zero change | 4.133 | 2.313 | 5.179 | 5.165 |
| Ridge | 3.979 | 1.505 | 5.569 | 5.165 |
| Earlier sensor predictor | 3.975 | 1.926 | 5.255 | 5.161 |
| Frozen random teacher | 4.205 | 2.361 | 5.262 | 5.174 |
| Unpaired JEPA | 4.162 | 2.320 | 5.223 | 5.218 |
| Paired JEPA | 4.150 | 2.262 | 5.260 | 5.227 |
| Direct XY | 3.744 | 1.546 | 5.156 | 5.169 |

Each value is RMSE in mm averaged over fits after taking one root per fit. Within each fit we average equally over all applicable payloads, tiles, launches, families and commands or unordered command pairs. The first column reproduces the [historical scores](../sweep/results/summary.csv). [Aggregate errors and bounds](../sweep/action_contrasts/summary.csv) · [Individual fits](../sweep/action_contrasts/fits.csv) · [All 36 settings](../sweep/action_contrasts/grid.csv)

For an error vector $e_a=\hat d_a-d_a$, the complete pair set gives an exact decomposition.

$$
\frac{1}{8}\sum_a e_a^2
=\bar e^2+\frac{7}{16}\frac{1}{28}\sum_{a<b}(e_a-e_b)^2 .
$$

This follows by expanding the sum over pairs to obtain $8\sum_a(e_a-\bar e)^2$. We apply the identity to squared errors before averaging across fits. The direct predictor saves 3.06549 mm² overall, of which 2.95892 mm² comes from the common shift. Its action-gap gain before weighting is 0.24359 mm² with a pooled one-sided 95% lower bound of 0.10339. The paired JEPA's corresponding gain is −0.84932 mm² with lower bound −1.30741. Against ridge it gains 3.34286 mm² with lower bound 0.80144, yet it loses to direct XY by 1.09292 mm².

The [largest paired-JEPA error](../sweep/action_contrasts/pairs.csv) occurs for commands 6 and 7, at 7.322 mm versus 7.337 mm for zero. Commands 0 and 5 have identical endpoints across floors. Their true gap change is zero and the paired JEPA predicts 0.250 mm RMS. Every model gives exactly zero on A/A.

## What repeats across launches?

For a contrast $y$ with launches 1 and 2, its mean square equals the mean product $y_1 y_2$ plus half the mean squared difference. All entries below are in mm². Only conditionally independent launches with equal conditional means justify interpreting the first component as repeatable power.

| Quantity | Mean square | Mean cross-product | Half mean squared difference |
| --- | ---: | ---: | ---: |
| Floor effect | 17.084 | 11.280 | 5.804 |
| Common shift | 5.348 | 4.562 | 0.786 |
| Action gap | 26.825 | 15.356 | 11.469 |
| Load interaction | 26.672 | 5.939 | 20.734 |

An algebraic check explains one limitation of ridge. In the [source archive](../sweep/integrate.py), the first edge $U$ varies with load, the last $V$ with tile and the middle edge $R$ with neither, within a family. Each predictor of the form $f_a(U,R)+h_a(R,V)$ therefore has a floor effect independent of load. Its load interaction vanishes in exact arithmetic. The archived affine model gives 0.0000093 mm RMS, consistent with numerical rounding. A mechanism that combines $U$ and $V$ must still beat zero on this interaction to show useful recombination.

## Additional check before decoding position

After seeing the endpoint results, we captured the paired JEPA's 32 predictor outputs on each command and matched them to the EMA teacher's codes on the verified actual futures. All source-only forecasts were saved in memory before loading those futures. The decoded forecasts matched the archive. We applied the same four contrasts coordinate by coordinate with no reader or refit. Each column averages five ratios, one per fit, preserving each teacher's own coordinate system.

| Latent quantity | Teacher cross-product / power | Forecast RMS / teacher RMS | MSE reduction vs zero change |
| --- | ---: | ---: | ---: |
| Floor effect | 38.21% | 14.71% | 2.34% |
| Common shift | 54.15% | 33.55% | 9.61% |
| Action gap | 34.97% | 5.40% | 0.81% |
| Load interaction | 21.14% | 3.59% | 0.07% |

Action-gap amplitude ratios range from 2.92% to 8.63%. All five fits gain slightly on the latent action gap. That gain does not carry through to forward travel in aggregate. The physical readers vary by command, so reading a command difference and subtracting two decoded positions are different operations. Neither a small gain nor a low amplitude alone reveals how much of a teacher's code is predictable from source histories. [All teacher powers and errors](../sweep/action_contrasts/latent.csv)

## Scope and next decision

The [historical split](../sweep/DESIGN.md) contributes 32 previously exposed families 320–351, three loads, twelve tile comparisons, two launches and eight constant commands. Every launch and family stays in the evaluation. Worlds meet only during scoring. We use 5,000 common whole-family resamples with seed 72130001, averaging squared losses across fits first. Pooled bounds apply to one summary at a time. Grid bounds use maximum centered deviation over the 36 settings separately per comparator and model. They condition on the fits, with no adjustment across models and targets. These exploratory results change no primary criterion. No training, new families, hardware or Démiurge trajectories enter this analysis.

Keep direct XY as a control and stop the relative-response claim for the frozen JEPA. Before scaling, test whether source histories support a load-dependent response beyond an additive predictor and a simple interaction between the two varying edges. Retain the original effect and ordinary XY checks. A decision test additionally needs forecasts for actual command switches.

## Reproduce

From the repository root with the [existing CPU setup](../sweep/README.md), the endpoint evaluation needs only NumPy. For all five files, use PyTorch and point `CACHE` to the [verified future traces](readout.md#reproduce). Alternatively replace `--cache "$CACHE"` with `--assets "$ASSETS" --jobs 2` to regenerate the same traces with the original simulator assets.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash sweep/verify.sh --network
python sweep/test_action_contrasts.py
out=$(mktemp -d)
python sweep/action_contrasts.py --out "$out" --cache "$CACHE"
for file in fits grid pairs summary latent; do
    cmp "$out/$file.csv" "sweep/action_contrasts/$file.csv" || exit 1
done
```

Omit both source flags for the four endpoint files only.
