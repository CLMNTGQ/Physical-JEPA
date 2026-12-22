# Which predictable changes matter to the robot?

23 December 2026 · Development experiment · [Design before scoring](response-design.md) · [Code](../sweep/response.py) · [Scores](../sweep/response/summary.csv) · [Paired uncertainty](../sweep/response/contrasts.csv) · [Independent check](../sweep/reader_space.py)

## Verified progress

The frozen JEPA predicts eight possible futures from other load–floor combinations. We fitted a small correction to its future embeddings, giving priority to errors that recur on a second start. On the signed change of floor, mean latent RMSE fell from **0.26896 to 0.25020** (6.98%). Error on the signed change in forward travel fell from **4.150 to 4.004 mm**. The first call uses no measurement of the target combination. All five neural models, target encoders and position readers stayed frozen.

The representation test passes on both family blocks. Latent RMSE for the proposed correction, a variance filter with the same rank, and the original forecast is 0.26874, 0.27286 and 0.29236 on families 320–335. On families 336–351 it is 0.23015, 0.23247 and 0.24331. The unfiltered correction is also worse in both blocks. A cyclic shift of training floor labels degrades predictions.

## Failures and limitations

**The physical test fails.** The variance filter has lower point error in mm. Dropping the body interaction also improves the physical point estimate. Direct endpoint supervision with the same kernel reaches **3.512 mm**, the strongest comparison here. There is no basis to claim superiority, learned load recombination or a decision improvement. The independently trained direct XY network has a different training budget. The kernel control isolates how well the new source features work with explicit position labels.

| Forecast | Latent effect | Forward effect (mm) | Change in action gap (mm) | Ordinary XY (mm) |
| --- | ---: | ---: | ---: | ---: |
| Zero change | 0.27222 | 4.133 | 5.179 | — |
| Original paired JEPA | 0.26896 | 4.150 | 5.260 | 9.994 |
| Full residual | 0.26265 | 4.101 | 5.283 | 9.951 |
| Variance, rank 8 | 0.25348 | 3.990 | 5.087 | 9.937 |
| **Repeatable residual, rank 8** | **0.25020** | **4.004** | **5.135** | **9.961** |
| Repeatable residual, floor term only | 0.25178 | 3.983 | 5.070 | 9.947 |
| Shifted training floors | 0.29685 | 4.225 | 5.451 | 10.313 |
| Historical direct XY network | — | 3.744 | 5.156 | 8.954 |
| Direct XY differences, same kernel | — | 3.512 | 4.787 | — |

Each cell averages per-fit RMSE. The supervised kernel is deterministic and forecasts centered differences only. For each of the 28 unordered command pairs, the action comparison measures how a change of floor alters the forward distance between commands. This is separate from changing commands during a walk. [Frozen action analysis](action-contrasts.md) · [All 152 scores](../sweep/response/scores.csv)

## Why the rankings reverse

For each action let $u$ be its unit forward-reader vector in the 32-dimensional teacher space. For the forecast error $e$ on the A-minus-B code, decompose

$$
\|e\|^2 = (u^\top e)^2 + \|e-u(u^\top e)\|^2 .
$$

Only the first term can affect this linear forward reader. Recovering squared error with respect to the teacher's decoded output also needs that reader's squared norm and physical scale. Actual ground truth may differ from the decoded teacher.

| Mean latent squared error per coordinate | Along reader | Orthogonal | Total |
| --- | ---: | ---: | ---: |
| Frozen | 0.00032382 | 0.07208384 | 0.07240766 |
| Variance filter | 0.00028463 | 0.06405233 | 0.06433696 |
| Repeatable residual | 0.00029236 | 0.06239110 | 0.06268346 |

In this [post hoc check](reader-space-design.md), 99.68% of the total MSE reduction versus the frozen model is orthogonal to the reader. The orthogonal space has 31 dimensions and already contains most error. Relative to its own baseline the parallel error also falls, by 9.71%. **The decisive comparison is against the variance filter.** The repeatable residual reduces total latent MSE by 2.57% but increases parallel MSE by 2.72%. The two objectives rank the methods differently. This says nothing about other readers, lateral motion or all the information in the representation. [Per-fit components](../sweep/response/reader.csv)

## What is being predicted?

Each training example has the original action-conditioned forecast $p(h)$ and two EMA targets $z_1,z_2$. Concatenate eight commands into 256 coordinates. For each launch $r$, form a row of $E_r$ by subtracting $p$ from $z_r$ and centering that residual across training floors for a fixed family and load. Define

$$
C = (E_1^\top E_2 + E_2^\top E_1)/(2n), \qquad
\widehat z(h)=p(h)+k(h,H)(K+0.05I)^{-1}\tfrac{E_1+E_2}{2}\,P_8(C).
$$

$P_8$ projects onto at most eight leading positive eigenvectors. All [30 fits](../sweep/response/ranks.csv) retained eight. With conditionally independent launches of equal mean the cross moment cancels the independent noise contribution in expectation. Two launches cannot verify that assumption. Substituting the average second moment of each launch gives the variance control. An identity projection keeps the full residual.

The kernel uses standardized command-2 histories from the three available paths. Let $v$ be the vector for source walks on the candidate floor, $u_b$ for the loaded body on references. Use $k=\langle v,v'\rangle(1+\langle u_b,u_b'\rangle)$ after width scaling. Center the floor block within each family and load on the fitting side only. At inference, each candidate uses the fixed global training transform. Removing the product leaves just the floor inner product. The adapter predicts a correction to future embeddings without endpoint labels. The historical JEPA reader was supervised. No gradients or search were used in this experiment.

### Scope and uncertainty

Each of six folds fits 384 condition rows from 16 other families and both other loads. Holding out a load also excludes all its target pairs from the adapter. Earlier JEPA weights and transforms predate this exclusion. The model receives neither the held-out launch, another candidate, simulator state nor an identifier. The evaluation uses 32 previously examined families, 12 tile comparisons including A/A, three loads, two launches and all eight commands at 1.6 s. Earlier [true-future readouts](readout.md) are diagnostic only. This exploratory follow-up reuses the reconstructed futures for fitting on separate folds. No new trajectories or independent confirmation.

We averaged squared losses over seeds before 5,000 paired family resamples. Against the frozen model, mean differences in MSE are −0.00972 [−0.01626, −0.00409] latent and −1.183 [−1.717, −0.737] mm² forward. Against the variance filter the corresponding values are −0.00165 [−0.00261, −0.00086] and +0.120 [−0.028, +0.287] mm². The latter interval spans zero. These pointwise 95% summaries condition on the fits, ignore overlap of fitting folds and have no multiplicity correction.

## What might be a contribution?

The specific candidate is to predict the **repeatable change of an action contrast from other combinations**, then challenge whether that prediction survives evaluation in an independent physical coordinate. A legible failure is already available here. Even an improvement over matched-rank compression in the target space can reverse under a fixed physical reader.

- [Parra, Haufe and Dmochowski, 2019, Correlated Components Analysis](https://arxiv.org/abs/1801.08881) study dimensions that recur across repetitions. Our simple filter uses a symmetric cross moment, without their covariance ratio.
- [Byrd, Wright and Ha, 2026, CF-JEPA](https://arxiv.org/abs/2610.00727) factorize controllable and uncontrollable features. Here the split is by recurrence across launches of the same experiment.
- [Li et al., 2026, A²-JEPA](https://arxiv.org/abs/2612.28528) use excitation and inverse dynamics to reveal action consequences. We keep the original action set and fixed weights.
- [Balestriero, LeCun and Varaku, 2026, Counterfactual World Models](https://arxiv.org/abs/2611.24778) use an observed factual outcome and action differences for a counterfactual. This test precedes the first target interaction. No factual target outcome is available.

These precedents narrow the research question. We make no priority claim. The next test should ask whether repeatable latent errors predict a later, independently measured sensor change under an action switch. Freeze the sensor evaluation before fitting. Require a gain against a matched variance filter, direct prediction and zero, with the original XY guard. No use of the new simulator until its numerical checks pass.

## Reproduce

Follow the [CPU setup and verified cache instructions](readout.md#reproduce). The second implementation uses Cholesky solves, the difference between average and noise second moments and explicit enumeration of command pairs. It checks all 152 pooled RMSE entries to absolute tolerance 0.000001.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash sweep/verify.sh --network
python sweep/test_response.py
out=$(mktemp -d)
python sweep/response.py --cache "$CACHE" --out "$out"
python sweep/reader_space.py --cache "$CACHE" --scores "$out/scores.csv" --out "$out/reader.csv"
for name in scores reader ranks summary contrasts; do
    cmp "$out/$name.csv" "sweep/response/$name.csv" || exit 1
done
```

For a single command including both earlier diagnostics, run `bash sweep/verify_response.sh --cache "$CACHE"`. With only the pinned simulator assets available, use `bash sweep/verify_response.sh --assets "$ASSETS"`. The second route reconstructs a temporary trace cache and checks its digests before scoring.
