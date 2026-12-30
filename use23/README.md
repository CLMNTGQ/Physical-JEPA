# Does JEPA predict how the spring response changes with speed?

30 December 2026 · Cycle 23 · 5 January 2027 review · [Design](DESIGN.md) · [Experiment note](../research/JOURNAL.md#threshold-response-by-command)

**JEPA predicts a useful change at each speed. Its advantage over simpler predictors is local.** The difference-loss JEPA beats zero change and its fixed-teacher control in both blocks for all 15 mode–speed combinations. It has lower error than every alternative in both blocks for only three. When predicting the difference between the fastest and slowest responses, it leads in one of five modes. Keep the [failed primary comparisons](../research/mode-transfer.md) closed.

## What changes with the evidence?

At 200 ms define D as displacement on support A minus displacement on B. The evaluator subtracts D with the extra spring disabled from D with it enabled, matching family, link mode, observation noise and command. Call this change Δ. The extra spring acts beyond 10 mm of travel. For the last row below, subtract Δ at 0.24 m/s from Δ at 0.60 m/s **within the same family and fit**. This contrast removes any common offset across commands.

The nominal mobile guide has a secondary grounding spring of 140 N/m. Values below are pooled across both blocks, in mm. The size of the true change is also the error of predicting zero change.

| Speed (m/s) | True Δ RMS | JEPA predicted Δ RMS | JEPA RMSE | Gaussian kernel RMSE | Direct signed RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.24 | 0.401 | 0.562 | 0.249 | **0.126** | 0.352 |
| 0.42 | 1.645 | 1.450 | **0.367** | 0.413 | 0.518 |
| 0.60 | 2.881 | 2.379 | **0.709** | 0.716 | 1.257 |
| 0.60 minus 0.24 | 2.489 | 1.859 | 0.787 | **0.611** | 1.546 |

The [pooled comparison](../mode_test/threshold.csv) gave almost equal errors for this mode, 0.4828 mm for JEPA and 0.4826 mm for the kernel. Splitting by command reveals a reversal. JEPA overstates the RMS response at low speed and understates it at high speed. Its predicted contrast has about 75% of the true RMS amplitude. The contrast error is higher than the kernel's in each block (0.770 vs 0.594 mm and 0.804 vs 0.628 mm). RMS describes variation and magnitude across families and fits. It cannot establish a bias of the same sign in every family.

## All settings

Lowest RMSE in each block. A single entry means the same model leads in both. The split cell gives block 1 then block 2. JEPA here denotes the difference-loss model. The two direct entries denote the signed-only predictor and the trajectory network with matched difference losses, respectively.

| Guide | 0.24 m/s | 0.42 m/s | 0.60 m/s | 0.60 minus 0.24 |
| --- | --- | --- | --- | --- |
| No link | Kernel | Kernel | Kernel | Signed kernel |
| Locked | Signed kernel | Direct signed | Direct signed | Kernel |
| Mobile, 35 N/m | Kernel | JEPA / Kernel | JEPA | JEPA |
| Mobile, 140 N/m | Kernel | JEPA | JEPA | Kernel |
| Mobile, 560 N/m | Direct trajectory, matched | Direct signed | Direct signed | Kernel |

[All 600 scores](commands.csv) cover ten predictors, five modes, three commands plus one contrast, and both blocks separately and pooled. Each block contains 192 exposed families, reused across conditions. The six neural fits share training data. We average squared errors over fits and families before taking the square root. The [full controls](../mode_test/DESIGN.md) include ordinary JEPA, both direct trajectory models, the signed network, the trained encoder with a fixed random teacher, the linear predictor, both kernels and zero. Readers given future observations and the known-law inverse are excluded.

**Post hoc sensitivity.** We [checked](AUDIT.md) the effect of dropping the same initialization from every neural model. The lead survives all six omissions at 35 N/m and 0.60 m/s and at 140 N/m and 0.42 m/s. At 140 N/m and 0.60 m/s it survives three omissions, and on the 35 N/m contrast it survives four. At 35 N/m and 0.42 m/s the two-block lead appears in three omissions despite the original split. It never appears elsewhere. These overlapping checks use the same families. They cannot establish a new primary result or quantify uncertainty over new training populations.

## Evidence boundary and controls

Each forecast had a body and **one** support, each observed on reference partners at 0.15 and 0.50 m/s for 500 ms at 50 Hz. The predictor receives the command or produces its indexed output. No target-pair experience enters a forecast. Only the evaluator compares supports and thresholds. The forecasts use the historical 2 ms integration step. The [earlier refinement](../mode_test/results/numerics.csv) compares 2 and 1 ms. The identifiability study uses separate diagnostics and shorter observation windows.

With matched noise, exchanging only weak histories leaves the packet identical to the spring-off input. Exchanging only strong histories gives the entire spring-on input. Both identities hold exactly in all five modes. This isolates the source of the matched change. Weak histories may still help estimate other physical parameters. We checked 480 [latent swap scores](../mode_test/latent_results/swaps.csv) across self, weak, strong and full replacements. Agreement with the earlier results does not establish a unique learned representation. Nothing here tests the value of a paid observation, a sequence of corrective actions or a walking robot.

## Reproduction

From this directory, Python 3.12 and NumPy 2.3.5 suffice for the checks below. [Per-fit errors](fit_mse.csv) are block means in mm². The final column is the MSE of the within-family contrast. The tests reconstruct the true responses, compare the fit and block aggregates with archived results, verify swap identities and check that changing an included forecast fails its hash check. [Ranking code](ranking.py) reports every block winner and all omission counts.

```bash
export OPENBLAS_NUM_THREADS=1
sha256sum -c SHA256SUMS
python -m unittest -v test_commands
python ranking.py
```

The [full audit](commands.py) additionally requires the original temporary predictions.npz from [the previous experiment](../mode_test/README.md). The 400 MB archive is outside this repository. We verified all 429 eligible [forecast hashes](../mode_test/results/fits.csv) before scoring, including the original mixed panel as a provenance check. Only the ten paired conditions enter these results. The hash covers unrotated forecasts for one condition and fit as little-endian float64. No model was fitted for this audit.

```bash
work=$(mktemp -d)
python commands.py "$ARCHIVE" "$work/commands.csv" --fits "$work/fit_mse.csv"
cmp commands.csv "$work/commands.csv"
cmp fit_mse.csv "$work/fit_mse.csv"
```

Set `ARCHIVE` to the forecast file. Without a retained copy, reproducing the raw forecasts requires the original [learner and prediction stages](../mode_test/replay.sh) with their temporary directory preserved. The compact error tables alone cannot reconstruct individual forecasts.
