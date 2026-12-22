# Does the paired JEPA preserve a change of floor?

22 December 2026 · [Design and scope amendment](paired-replay-design.md) · [Frozen model](jepa-architecture.md) · [Decision](../AIDR/0020-audit-the-frozen-sensor-target.md)

**Decision.** Keep the negative benchmark. The source arc carries a detectable floor signal. Even with the actual future, the frozen target encoder and its reader recover the signed change less accurately than direct XY prediction from source walks. The ordinary JEPA further attenuates the response. A larger predictor alone has a weak justification.

All comparisons concern the original 1.6 s MuJoCo simulation on previously exposed families 320–351. No model was retrained. The new plate, recurrent 2A protocol, hardware and confirmation remain separate.

## Where the variation goes

The evaluator subtracts forward displacement on tile B from that on A. It includes all 36 payload and tile settings, including A/A, both launches and all eight commands. The table averages the root errors of five fixed initializations. Only the first three rows below are ordinary forecasts.

| Input and estimator | Signed-effect RMSE in mm |
| --- | ---: |
| Zero change | 4.133 |
| Source histories, direct XY network | 3.744 |
| Source histories, paired JEPA | 4.150 |
| True future from the scored launch, EMA target and reader | 4.036 |
| True future from the other launch, same target and reader | 4.296 |

Measured effect RMS is **4.133 mm**. The target and reader produce **2.511 mm** and the ordinary JEPA **0.486 mm**. Amplitude and accuracy tell different stories. For command 2 the reader with true futures has 5.679 mm error, compared with 5.169 mm from the forecast. On commands 0 and 5 the true change is zero and the teacher recovers it exactly. The forecaster still produces 0.038 and 0.263 mm RMS, respectively. See [all commands and fits](../sweep/diagnostic/teacher.csv).

With measured effect y, decoded true future t and prediction p, the squared errors obey

$$
E[(p-y)^2] = E[(t-y)^2] + E[(p-t)^2] + 2 E[(p-t)(t-y)].
$$

The mean cross term is −5.813 mm². The errors cannot be added as independent components. True futures contain launch-specific information unavailable before moving. Exchanging the two resets at fixed family, payload and tile removes access to the scored launch. The apparent benefit of using the true future reverses on average. This test cannot separate deficiencies of the target representation from those of the affine reader.

| Paired mean squared error, first minus second | Difference in mm² | 95% descriptive interval |
| --- | ---: | ---: |
| JEPA minus direct XY | +3.208 | [1.953, 4.568] |
| Same-launch teacher minus JEPA | −0.922 | [−1.738, −0.145] |
| Other-launch teacher minus JEPA | +1.243 | [0.405, 2.145] |
| JEPA minus zero | +0.143 | [−0.102, 0.413] |

[All contrasts](../sweep/diagnostic/intervals.csv) use the existing 5,000 family resamples with seed 72130001. Compute squared errors before averaging across fits. The additional intervals are pointwise percentile summaries conditional on these fits, without multiplicity adjustment. The 32 families are the resampling units. No observation is an independent replication of the primary test.

## Can one source library reveal the floor?

The first two edges are invariant across floors. For the third edge, three reference payloads share the same target floor. Keep the three paths together and count a difference if any stored sensor has changed by the cutoff. The 352 comparisons reuse base tiles within families. A comparison relies on both worlds.

A separate supervised diagnostic fits the two class centroids on 16 families, then exchanges the two halves. At evaluation each example contains only its own three reference walks. The fitting fold supplies per-feature scales, with scale one for constant features. The two classes are A and a uniform mixture of the 11 alternatives. Ties go to A. Balanced accuracy averages the two recalls. This measures a simple rule's performance on familiar floor classes. It establishes neither identification of a particular alternative nor prediction for an unseen load–floor combination.

| Source command | Time | Distinct pairs | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Turn 5 | 1.6 s | 0 / 352 | 50.00% |
| Arc 2 | 1.0 s | 253 / 352 | 57.39% |
| Arc 2 | 1.6 s | 352 / 352 | 69.03% |

[All times and recalls](../sweep/diagnostic/sources.csv) retain the weak early results. At 1.6 s the arc classifier recovers 84.38% of base examples and 53.69% of alternatives. Neither the turn nor the arc tests the new composite probe.

[Masking experiments](../sweep/diagnostic/masks.csv) replace one source command on all three final edges with its training sensor means, keeping command tags. Masking the turn leaves 0.476 mm predicted effect RMS. Masking the arc makes the two inputs identical, giving zero predicted change for every fit. XY error increases from 9.994 to 10.119 mm in the latter control. These artificial histories isolate numerical dependence. They do not measure the effect of executing a different walk.

## Could an amplitude correction rescue the forecast?

The small predicted variation suggested a separate, post hoc check. Give the evaluator all answers and find the smallest possible squared error under a nonnegative multiplicative correction. For signed predictions p and changes y, the best multiplier is $a = \max(0, \sum p y / \sum p^2)$, with zero used when the denominator vanishes. Use one coefficient per fit, then one per fit and command. Broadcast predictions across both launches and keep all null cases. This is an optimistic in-sample lower bound on error for these restricted corrections alone.

| Signed-effect RMSE in mm | Original | One multiplier | One multiplier per command |
| --- | ---: | ---: | ---: |
| Paired JEPA | 4.150 | 4.125 | 3.983 |
| Direct XY | 3.744 | 3.741 | 3.488 |

Even with eight answer-informed gains per fit, the JEPA remains less accurate than unadjusted direct XY on all five matched fits. Rescaling alone cannot close this gap. It remains possible that a different target, reader or action-specific representation could help. These coefficients stay inside the diagnostic. [Code](../sweep/scale_bound.py) · [Results by fit](../sweep/diagnostic/scaling.csv)

## Provenance and replay

The released archive lacked the complete eight-sample sensor targets. We first reconstructed families 320 and 321 with a recording wrapper around the sweep integrator. While that run was active, a second replay using the pinned robot wrapper covered all 32 families. The [pilot hashes](../sweep/diagnostic/pilot/traces.csv) match the corresponding [full reconstruction](../sweep/diagnostic/traces.csv). The [two-family scores](../sweep/diagnostic/pilot/teacher.csv) cannot substitute for the full results.

All 18,432 continuous walks matched archived terminal XY, minimum alignment and first-hit tick at storage precision. All 4,608 available three-sample packets matched. Other future samples were regenerated. Each digest covers one little-endian float32 array in C order by load, reset, tile, command, eight times and 20 sensors. The original controller and sensor timing are unchanged. Only the evaluator loads true futures. Forecasts, normalizers and training readers remain frozen.

Run from the root with the [CPU dependencies](../experiments/microduck/README.md). The first block checks the archive and independently replays the source audit without fetching robot assets.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash sweep/verify.sh --network
python sweep/test_diagnostic.py
```

For the complete reconstruction use a fresh output directory. Set the number of workers as appropriate. The recording wrapper runs the same agreement checks on every family. Compare the generated traces by digest before interpreting differences in scores.

```bash
assets=.physical-jepa-cache/assets
bash experiments/microduck/fetch.sh "$assets"
out=$(mktemp -d)
python sweep/teacher_replay.py --assets "$assets" --out "$out" --jobs 4
python sweep/teacher_replay.py --assets "$assets" --out "$out/pilot" --pilot --jobs 2
python sweep/source_audit.py --out "$out"
python sweep/scale_bound.py --out "$out"
for file in traces teacher intervals sources masks scaling pilot/traces pilot/teacher; do
    cmp "$out/$file.csv" "sweep/diagnostic/$file.csv" || exit 1
done
```

[Future replay](../sweep/teacher_replay.py) · [Source audit](../sweep/source_audit.py) · [Tests](../sweep/test_diagnostic.py)

## Next discriminating test

On separate development families, test whether the frozen target preserves the part of the effect shared by independent launches. Compare a matched linear reader on raw future sensors against the same reader on target codes, with equal fitting budgets and held-out combinations. Keep true-future measurements in evaluation. If both lose the signal, check sensor timing and repeatability before training another encoder. Any new JEPA still has to beat controls using only eligible source evidence and preserve ordinary trajectory accuracy.
