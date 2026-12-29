# Does learning differences help predict the effect of a support change?

29 December 2026 · Controlled development experiments 15–17 · [Protocol before training](https://github.com/CLMNTGQ/Physical-JEPA/commit/e63441165638ff259f8043527f9d0e18828b3f4e) · [Code and replay](../fixtures/README.md) · [Structural control](fixture-ident.md)

**The combined JEPA failed the planned comparison.** One individual modification, training on differences between commands and between supports, deserves a separate replication. On the two-mass system it reduced signed-effect RMSE at 200 ms by 30.4% relative to the original Gaussian kernel. On a new combination of mass and stiffness in the one-mass system the kernel was better. Across the entire two-mass trajectory the kernel also remained better. All comparisons are on development families.

## What the models had to infer

A horizontal guide is launched at known initial speeds. For a new mass and two new supports, the model sees the mass move on a reference spring and each support move under a reference mass. Each source experiment lasts 500 ms at speeds of 0.15 and 0.50 m/s. Only noisy displacement samples are observed. The model forecasts each new mass and support combination separately, with no observation of that combination. At 0.24, 0.42 and 0.60 m/s we ask how far the mass moves on A minus how far it moves on B. The primary metric is the root of mean squared error in that signed displacement at 200 ms, pooling speeds, families and fits.

The first three mechanical laws cover a damped spring, a relaxing branch and an additional spring that engages above 10 mm. The fourth adds a second moving mass. Fitting used 1,152 families and excluded every high-mass, high-stiffness pairing. The first column below uses new draws from the fitting distribution. The other two columns use identical high-mass and high-stiffness draws and noise, changing the mechanism in the last column. Each column has 192 families. The coupled model is absent from training, including the reader fit.

## Primary screen

| Method · RMSE in mm | Familiar distribution | New combination | Second mass |
| --- | ---: | ---: | ---: |
| Zero change | 5.099 | 4.863 | 1.932 |
| Linear ridge | 0.817 | 3.845 | 2.608 |
| Gaussian kernel ridge | **0.202** | **0.850** | 1.349 |
| Direct MLP | 0.761 | 2.174 | 1.846 |
| GRU | 1.262 | 4.061 | 2.476 |
| Direct with all modifications | 0.660 | 2.406 | 2.149 |
| Plain JEPA | 0.963 | 1.962 | 1.349 |
| JEPA with persistent features | 1.510 | 3.242 | 1.864 |
| JEPA with two time scales | 1.011 | 2.472 | 2.094 |
| JEPA with difference losses | 0.643 | 1.379 | **0.939** |
| Combined JEPA, primary candidate | 0.773 | 1.884 | 1.545 |
| Equation inversion, separate supports | 0.023 | 0.031 | 0.022 |

Bold indicates the lowest data-only error in the original screen. The final row is a diagnostic with a catalogue containing the exact governing equations, including coupling. It infers the law and continuous parameters from source histories. It is the practical choice under those assumptions. The two-mass signal is smaller, as the zero row shows. A lower error between columns alone does not demonstrate improved transfer.

The combined candidate needed a reduction of at least 5% over the strongest data-only baseline on **both** transfer panels, with consistent improvements across family halves and the other [predefined checks](../fixtures/DESIGN.md). It lost on both. Pooling half the features across launch velocities and applying a fixed two-scale transform each degraded the plain JEPA in both transfer tests. These results concern these implementations and budgets only.

[All metrics by law and block](../fixtures/results/summary.csv) · [Individual runs](../fixtures/results/fits.csv) · [Family errors](../fixtures/results/family_mse.csv) · [Original comparisons](../fixtures/results/contrasts.csv)

## What survived the stronger controls?

The difference-loss JEPA was one of five planned variants. Its selection for closer inspection and the following [matched factorial comparison](../fixtures/MATCHED-DESIGN.md) are exploratory. Each entry uses the same three seeds, sampled families and optimizer schedule. The four columns specify the loss added to the ordinary forecast loss.

| Test and prediction space · RMSE in mm | None | Command differences | Support differences | Both |
| --- | ---: | ---: | ---: | ---: |
| New combination, displacement | 2.174 | 2.098 | 1.656 | 1.834 |
| New combination, latent | 1.962 | 1.400 | **1.233** | 1.379 |
| Second mass, displacement | 1.846 | 1.589 | 1.343 | 1.400 |
| Second mass, latent | 1.349 | 1.245 | 0.997 | **0.939** |

The difference losses help in both prediction spaces. On the coupled system the gain from adding both terms is actually larger in direct prediction (1.445 mm²) than in latent prediction (0.938 mm²). The JEPA starts from a lower error. These numbers do not isolate an advantage of the EMA target alone. The shared affine reader, latent geometry and source variance penalty also differ between the two systems.

At 200 ms on the coupled system, the direct model with both losses minus its JEPA counterpart has a paired MSE difference of +1.079 mm² with a descriptive 95% interval of [+0.876, +1.311]. For the original kernel minus the same JEPA the difference is +0.937 [+0.764, +1.125]. On the one-mass recombination panel the kernel contrast reverses to −1.177 [−1.562, −0.837]. Each comparison has the same sign on both 96-family halves. We resampled families 2,000 times after averaging over training seeds. The intervals condition on the three fits and do not account for model selection, multiple comparisons or retraining. The three coupled JEPA errors are 0.419, 1.128 and 1.094 mm. Both additional kernel bandwidths also trail this variant on the coupled endpoint.

[Matched errors](../fixtures/results/matched.csv) · [Runs](../fixtures/results/matched_fits.csv) · [Paired differences](../fixtures/results/matched_contrasts.csv)

### Dependence on timing and sources

For the change of A minus B between 0.60 and 0.24 m/s on the coupled system, the intervention JEPA scores 0.310 mm versus 0.662 for matched direct and 0.743 for the original kernel. For absolute trajectories its error rises to 3.083 mm versus 1.935 for the kernel. Rotating the body history among other families increases its primary error from 0.939 to 0.990 mm. Averaging the three commands increases it to 0.973 mm. Both perturbations have modest effects. The model has not demonstrated accurate recovery of mass or a reusable material representation.

In a [post hoc timing audit](../fixtures/results/horizons.csv) it beats the kernel on signed displacement at 12 of 25 times with coupling and 6 of 25 without. Whole-trajectory signed RMSE with coupling is 1.306 versus 1.246 mm for the kernel. The time points share trajectories and are dependent. Preserve 200 ms as the original test and explicitly check phase sensitivity in any replication.

### What changes when the extra spring is invisible?

In a [separate two-law check](../fixtures/PAIRED-DESIGN.md), each of the 192 recombination draws is run twice with equal weight, toggling just the threshold spring. At 0.15 m/s the six weak reference traces across the two laws match in pairs. A weak-only estimator cannot tell which law generated them, even given the continuous parameters. Its best possible RMSE on this finite pairing is 1.402 mm. At 0.50 m/s the traces separate for every pair. The [inverse analysis](fixture-ident.md) verifies the observation boundary at a finer integration step too.

With both velocities the difference-loss JEPA reaches 0.978 mm and the kernel 0.689 mm. Both beat the bound for **weak observations alone**. The strong observation is useful and both methods exploit it. The [error decomposition](../fixtures/results/paired.csv) gives 0.359 versus 0.249 mm on half the difference between the two laws. The kernel is stronger here. This constructed two-law prior differs from the original three-law evaluation.

### Sensitivity to the mechanical setting

The [exploratory coupling grid](../fixtures/ROBUSTNESS-DESIGN.md) varies the attached mass and link stiffness around the original setting. Each cell below shows the **difference-loss JEPA / kernel / matched direct** RMSE at 200 ms. All values are in mm.

| Secondary mass | 70 N/m | 95 N/m | 120 N/m |
| --- | ---: | ---: | ---: |
| 0.30 kg | 0.958 / 1.243 / 1.524 | 0.976 / 1.254 / 1.498 | 0.965 / 1.232 / 1.461 |
| 0.45 kg | 0.927 / 1.358 / 1.463 | 0.939 / 1.349 / 1.400 | 0.921 / 1.247 / 1.322 |
| 0.60 kg | 0.891 / 1.541 / 1.425 | 0.898 / 1.578 / 1.328 | 0.880 / 1.469 / 1.206 |

Pooled over seeds, JEPA beats both controls in all nine cells at 200 ms, over the five readings from 160 through 240 ms, and on the 200 ms difference between the fastest and slowest commands. For signed effects the relative reduction versus the kernel ranges from 21.7% to 43.1% at 200 ms and from 12.5% to 39.2% over that window. Over the full 500 ms trajectory JEPA beats both in just three cells.

One of 27 seed-by-setting endpoint comparisons reverses, at 0.30 kg, 120 N/m and seed 1502 (1.243 mm versus 1.232 mm for the kernel). All 27 window comparisons favor JEPA over both controls. These settings reuse the **same 192 families** and the window was chosen after seeing the original time profile. They cannot be treated as nine independent replications. A subsequent [MuJoCo cross-check](../fixtures/results/bench_grid.csv) covers all nine settings on an independent grid of seven reference configurations and five speeds. The largest displacement difference from the 2 ms study solver is 0.001013 mm. The independent grid does not verify each random study draw. Halving the time step moves the signed answers at 200 ms by less than 0.001 mm across the grid. [All scores](../fixtures/results/coupling.csv) · [Central forecast replay](../fixtures/results/coupling_check.csv)

## Decision

Close the combined architecture on these draws. The result worth replicating is local in time and concerns the signed effect of changing the support under mechanical coupling. At this stage its cause could be an advantage at a particular phase of oscillation. Freeze the comparison before a new development sample, including the direct learner with the same losses, the kernel, a direct predictor of the signed effect and equation inversion. Report the complete time profile. The observed one-mass deficit, parameter-sensitive trajectory error and uncertainty across training runs remain part of the conclusion. No walking release, paid-sensing claim or paper claim follows from this pilot.
