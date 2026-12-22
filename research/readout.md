# Which future representation retains the repeatable floor effect?

22 December 2026 · [Design before scoring](readout-design.md) · [Previous diagnostic](paired-replay.md) · [Reader code](../sweep/readout.py)

## Verified progress

The raw sensor traces from one launch carry information about the effect of the floor on a second launch. Using the same linear reading rule, the frozen EMA teacher does worse than predicting zero change. This places a concrete limitation on the **linearly accessible** signal in these codes.

All readers use actual future sensors for evaluation. “Same” means the endpoint and trace come from the same launch. “Crossed” means the trace comes from the other launch at the same family, load, tile and command. Both directions count equally. Errors are RMSE in mm. Each row averages the roots over the available seeds.

| Reader input | Same effect | Crossed effect | Same XY | Crossed XY |
| --- | ---: | ---: | ---: | ---: |
| Command-specific mean, zero effect | 4.133 | 4.133 | 9.318 | 9.318 |
| Raw future, 160 values | **2.093** | **3.583** | **4.793** | 11.148 |
| Fixed random projection, 32 values | 3.909 | 4.284 | 7.055 | 10.790 |
| Frozen EMA teacher, 32 values | 4.329 | 4.678 | 7.564 | 10.262 |

For crossed effects, raw minus zero mean squared error is **−4.248 mm²** with a descriptive 95% interval of [−6.158, −2.587]. Teacher minus raw is **+9.060 mm²** [6.281, 12.163]. Teacher minus the equal-width random control is **+3.530 mm²** [2.032, 5.426]. All three directions agree across both family blocks. The corresponding [table](../sweep/readout/contrasts.csv) retains both blocks and all 20 contrasts.

For the measured signed effects d₁ and d₂, the mean cross-product over launches is 11.280 mm². Half the mean squared difference is 5.804 mm². Their sum recovers mean effect power of 17.084 mm². Interpreting the product as repeatable power assumes conditionally independent launches with the same conditional mean. [Breakdown by command](../sweep/readout/repeatability.csv)

## Failures and limitations

- **No pre-action prediction has improved.** These are privileged measurements. The original source-only JEPA, its published training reader and all five checkpoints are unchanged. The new teacher reader has a different fitting set and transform, so its score cannot replace the earlier 4.036 mm teacher result.
- **Ordinary endpoints do not transfer across launches.** All three sensor representations lose to the mean on crossed XY. Raw observations help for the paired contrast while retaining launch-specific motion that hurts endpoint prediction. Shared launch effects can cancel in A minus B.
- **The benefit varies by action.** The crossed raw reader improves over zero on commands 1, 3, 6 and 7, loses on 2 and 4, and ties on the nulls 0 and 5. The command 2 error is 5.447 mm against 5.236 mm for zero. [All 108 seed and command rows](../sweep/readout/scores.csv)
- **Exposure and capacity matter.** The readers hold out both families and combinations. The frozen encoders were trained on the earlier 256-family distribution. They have no corresponding guarantee of a combination holdout. The evaluated families were previously inspected. Raw features are wider. Equal penalties and width scaling cannot equalize the effective degrees of freedom of correlated representations.
- The paired intervals use the existing 5,000 whole-family resamples, seed 72130001, averaging squared errors across seeds first. They condition on the fitted readers. The two folds exchange training and scoring roles, so these pointwise percentile summaries omit reader fitting uncertainty and have no multiplicity correction.

## Computation and provenance

The [input revision](https://github.com/CLMNTGQ/Physical-JEPA/commit/c11d7d37325c2a4f59acee3ac6e63d32a780f299) supplies the frozen network export, [training transforms](../sweep/weights), original endpoint bank and [32 trace digests](../sweep/diagnostic/traces.csv). The evaluator verified all 18,432 reconstructed walks. No additional trajectories were sampled in this cycle. Only closed-form diagnostic readers were fitted. There was no encoder, predictor or policy optimization.

Exchange families 320–335 and 336–351. For every query load and alternative tile, exclude that load on both A and the alternative throughout reader fitting. Use the same reader for A and B on each command. Every solve sees 1,088 labels from 16 families, 34 other combinations and two launches. Set the A/A control using A twice with the reader excluding A and alternative 1. The ordinary XY metric averages coordinates, both endpoints and all settings, so A is repeated as in the original sweep. Signed effect is forward A minus B. Tile and payload indices route the diagnostic folds only.

The raw array is eight samples of 20 sensors. For each of five exports, apply its original channel normalization before encoding. The projection control takes standardized raw rows and a fixed Gaussian matrix for each of seeds 62181–62185. For all readers standardize each resulting feature from the fitting rows, divide by the square root of the width, center endpoints and solve ridge with penalty 0.05 and an unpenalized intercept. Keep the 1.6 s horizon and all eight commands.

## Reproduce

On Linux x86-64 use Python 3.12.16, NumPy 2.3.5 and PyTorch 2.8.0 CPU. From the repository root, provide one verified float32 file per family in a cache, named 320.npy through 351.npy. Axes are load, reset, tile, command, time, sensor with shape (3, 2, 12, 8, 8, 20). To work without the cache, use the alternative below with the [original CPU dependencies](../experiments/microduck/README.md).

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
(cd sweep && sha256sum --quiet -c SHA256SUMS)
python sweep/test_readout.py
out=$(mktemp -d)
python sweep/readout.py --cache "$CACHE" --out "$out"
for file in scores contrasts repeatability; do
    cmp "$out/$file.csv" "sweep/readout/$file.csv" || exit 1
done
```

Replace the cache command with the following to replay the same traces from pinned simulation assets. Both routes require every family digest to agree before scoring.

```bash
assets=.physical-jepa-cache/assets
bash experiments/microduck/fetch.sh "$assets"
python sweep/readout.py --assets "$assets" --jobs 2 --out "$out"
```

## Assumption to challenge

The loss could arise from the geometry of the target codes or conditioning of the linear reader. An equal-width random projection also misses the crossed zero benchmark, so compression deserves a separate test. Compare fixed, physically interpretable summaries of the same width against the EMA codes under the same split, with the feature map specified before scoring. Preserve crossed XY and the null commands. Defer scaling the predictor until the future representation reliably exposes the effect.
