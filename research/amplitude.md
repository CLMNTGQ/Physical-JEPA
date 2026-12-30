# Can an amplitude correction recover the missing physical effect?

28 December 2026 · [Protocol](amplitude-design.md) · [Frozen command intervention](command-routing.md) · [Full results](../sweep/amplitude/summary.csv) · [By checkpoint](../sweep/amplitude/fits.csv)

**A global change of scale cannot bring these five forecasts up to direct XY on the signed floor effect, even with access to the answers.** The strongest two-coefficient bound gives 4.045 mm against 3.744 mm for direct XY. The deficit holds for each checkpoint over the full panel. This narrows the diagnosis for the archived readers and sensor histories. A different representation, command-dependent calibration or richer reader is outside the bound.

## What was measured?

For each command, split the predicted change in representation into a mean over commands and a deviation from that mean. Apply the original linear reader for that command to each term, giving two contributions to forward travel in mm. Call them b and c. Even b varies across actions because the readers differ. Their sum recovers the published forecast. Compute the same contrasts on the two contributions separately.

For target vector y and matrix X with these two columns, the most optimistic squared error is the squared length of y minus its orthogonal projection onto the columns of X, divided by the number of entries. This permits any two real coefficients. We compute this distance separately for each model and each target using **all outcomes being scored**. No coefficient or code enters inference. The same calculation with one column tests a common gain, or the gain of c with b held fixed. All inputs to the frozen predictor were saved before accessing scored futures.

| Forward travel error at 1,600 ms, RMSE in mm | Signed effect | Action gap | Load change of gap |
| --- | ---: | ---: | ---: |
| Zero change | 4.133 | 5.179 | 5.165 |
| Direct XY | 3.744 | 5.156 | 5.169 |
| Frozen JEPA | 4.150 | 5.260 | 5.227 |
| Best possible scale on b + c | 4.124 | 5.150 | 5.149 |
| Best possible scale on c, fixed b | 4.084 | 5.215 | 5.183 |
| Best possible separate scales | 4.045 | 5.103 | 5.132 |

Each cell averages the roots for the five fixed checkpoints. All 32 exposed families, two launches, three payloads, 12 tile pairs including the null and eight commands count. The 28 gaps compare pairs of actions. Load change subtracts the gap at 15 g from that at 120 g.

On the primary effect, separate scales leave 16.377 mm² of pooled error against 14.018 mm² for direct XY. Even granting different scales **within each block**, mean root errors are 4.200 versus 4.082 mm on families 320–335 and 3.813 versus 3.372 mm on 336–351. The two secondary contrasts have some algebraic headroom. The projection uses the actual answers for each contrast separately. It establishes neither a deployable calibration nor an advantage on new families.

## What if the command-dependent code were exact?

We inserted the actual future teacher differences through the same frozen readers, without fitting. The first two rows keep the predicted common code change and replace only the deviations across commands. The last two use the entire teacher change. Each launch serves once as the scored trajectory and once as the alternative.

| Privileged input | Signed effect | Action gap | Load change of gap |
| --- | ---: | ---: | ---: |
| Centered part from scored launch | 4.105 | 5.370 | 6.115 |
| Centered part from other launch | 4.307 | 5.668 | 6.689 |
| Entire code from scored launch | 4.036 | 5.239 | 6.029 |
| Entire code from other launch | 4.296 | 5.622 | 6.725 |

Even the whole teacher from the scored trajectory leaves more error on the primary quantity than direct XY. This is a diagnostic of the existing code and linear readers together. It cannot establish that the sensors lack physical information. [Raw futures](readout.md) support a stronger diagnostic under a different reading protocol. Neither type of future is legal before the first movement.

## Decision

Stop pursuing a global amplitude correction on this archive. Retain the predictor and reader interventions as [evaluation requirements](../AIDR/0003-disentangle-predictor-accuracy-from-decoder-compatibility.md). The [historical motor error](../sweep/MOTOR-AUDIT.md) and family reuse limit interpretation. On qualified data, first check whether the payload changes the signed straight-versus-turn response to the support across independent launches. Compare the same sources against direct XY and a physical rule. Use the extra spring disabled as a mechanism control. Keep the primary target fixed.

Run `bash sweep/verify_amplitude.sh "$CACHE"` with the [verified historical futures](readout.md). The [evaluator](../sweep/amplitude.py) validates every trace, reproduces the intact and mean predictions and checks the distance inequalities. The [tests](../sweep/test_amplitude.py) include rank-deficient directions, launch exchange and block aggregation.
