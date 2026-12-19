# Reproduce P1b

[Prospective settings and prior work](../../research/contact-protocol.md) · [Tables](../../results/contact). This is a development study on newly simulated families. The 27 neural fits are comparators. No new P2 architecture is fitted.

Use the [project installation](../../README.md#run-the-study) and execute from the repository root with assertions on. The generating environment used Python 3.12.16 on Linux, PyTorch 2.8 CPU, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
CACHE=.physical-jepa-cache/contact
python experiments/contact/learn.py --cache "$CACHE" --jobs 5
python experiments/contact/pilot.py --cache "$CACHE"
python experiments/contact/audit.py --cache "$CACHE"
git diff -- results/contact
python experiments/contact/figures.py
(cd paper && pdflatex -interaction=nonstopmode -halt-on-error contact.tex)
```

To replay from weights alone, point `CACHE` at the directory containing the 27 state dictionaries and skip `learn.py`. Both evaluation commands also take `--out /path/to/tables`. The plotting command uses the versioned tables and accepts `--figures /path/to/figures`. The audit can compare the projection and decoder to an existing evidence bundle with `--ref /path/to/platform-ref.npz`. The repository regenerates that fixed readout strictly on the original reference families. No release of that earlier bundle is needed.

## Observation and fitting boundary

- [contact_data.py](contact_data.py) resimulates the two lateral support traces. A and C denote the reference shared by two bridges and the separate reference respectively. All other slots, noise, commands, goals and evaluation targets stay matched. Only a single tagged memory enters prediction. Target cases and their weights are used by the evaluator. Each training family supplies a single sampled history and future, with the same future across the three training associations.
- [residual.py](residual.py) knows the force law, candidate loading times, and nominal noise level. For each loading order it estimates the two unknown drives by fitting radial profiles to positions. A likelihood ratio using their residuals gives a soft estimate of which reference yielded first. The estimator transports the estimated drives through the recovered middle and terminal maps. It regresses the observed training trajectory minus the two-forecast midpoint onto the signed, likelihood-weighted forecast difference, with one coefficient bounded to [−1, 1]. This coefficient calibrates trust in the cue. Neither the order nor the correct target identity supervises the regression. The graph control assigns equal mass to the same two estimated responses. It uses mechanical inversion for trajectory shape. It ignores timing evidence when choosing the weights.
- [learn.py](learn.py) uses the existing adaptive joint-embedding predictor and the existing raw trace variant plus a direct probabilistic MLP. All infer from the same raw traces and local structure. Sign-correct and average three axial readings on the repeated pair. Pair either shared bridge with C, using the single shared lateral observation. The two routes within each such input share no pair. Train with a randomly selected bridge per batch element. At test time pool 16 draws from each bridge choice. The previous network's gate and representation are unchanged, with the observation adapter just described. It is refitted from scratch. The direct network maps 192 inputs through two 128-unit SiLU layers to a joint mean and four noise factors for all 128 output coordinates. It has 123,776 parameters versus 7,407 for the adaptive model and 8,044 for the trace model. This pilot matches observations and optimization schedules, not model capacity.
- The previous energy objective and optimizer run for 900 steps with no checkpoint selection. Each of three populations contributes 2,048 families. The same initialization seed is used across associations within a population. Weights and normalization are fixed before evaluation. No goal is supplied during fitting or inference. All methods use the eight original actions. The adaptive model is assessed in its native embedding and through the frozen ridge trajectory readout. Raw predictors are assessed directly and after projection. The decision minimizes expected physical cost over forecast draws.
- [metrics.py](metrics.py) computes the exact two-point energy score for physical forecasts. Neural draws use a stratified U-statistic for the diversity term with off-diagonal distances within each bridge and all distances across bridges. Mean-squared error uses the 32-draw sample mean. Energy is computed on seven projected action differences relative to action one. The independent [audit](audit.py) checks scalar position dynamics, the conditional Bayes calculation, the MSE decomposition and explicit pair sums.
- [pilot.py](pilot.py) enumerates four cells per development family, two loading orders crossed with two true transfers. Unknown at prediction, their exact weights are used only for scoring. Contrasts pair the same families across conditions. A separate training population or initialization would be needed to assess training uncertainty beyond the three fits.

## Table dictionary

| Table | Contents |
| --- | --- |
| `inputs.csv` | SHA-256 fingerprints of complete memory arrays in the two simulated onset orders and of the independently reconstructed balanced mixtures under the two possible targets. |
| `training.csv` | Family seeds, sampled training fingerprints and single fitted residual slope. |
| `bounds.csv` | Mean collision risks, conditional floors, minimum clean input separation, Gaussian integral and direct population checks. Tiny tails can underflow. |
| `fits.csv` | All 75 population, model and association comparisons. Five methods and five train/evaluation pairs per population. |
| `summary.csv` | Family losses averaged across fits. The graph rule is deterministic. Its replicated rows share predictions. |
| `effects.csv` | Paired differences in units of each space's own mean collision MSE. `cue_gain` is equal minus residual, `excess` residual minus conditional floor, `gain_*` residual minus named predictor. `frozen_shift` compares the .75 fit to the population-matched fit. `break_link` removes the association without refitting. |
| `sensitivity.csv` | Same fitted slopes with zero or nominal sensor noise and both integration steps. Estimation retains the nominal step. |
| `shift.csv` | Secondary contrasts added after inspecting the primary results. Independent minus associated loss for fixed .75 predictors. MSE is divided by the collision scale, energy and regret are unscaled. |

`pC` is the probability mass of draws closer in raw trajectory MSE to the true C alternative than the true A alternative, splitting ties equally. Only the evaluator sees those alternatives. `pC_fastA` and `pC_fastC` condition on onset order. `mass_rmse` measures the RMS difference from the nominal C frequency within each order, pooled across families, orders and fits. At independence it measures departures from half. Outside independence it also includes any ambiguity in detecting the order. The Brier score averages against realized alternative identities.

A positive effect is interpreted in its defined direction. The intervals use the influence function of a ratio of means across the 1,024 families, conditional on the three fits. All intervals and the stopping decision are descriptive. Neither a derived posterior nor a matched replay constitutes an independent physical replication.
