# Reproduce the fixed-command memory pilot

[Study design](../../research/reliability-design.md) · [Results and limits](../../research/reliability-results.md) · [Tables](../../results/reliability) · [Paper](../../paper/main.pdf)

Use the [preload environment](../preload/README.md) with Python 3.12.16 on Linux x86-64, CPU PyTorch 2.8.0, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. Run from the repository root with Python assertions enabled. Keep the earlier study modules in place. All simulations run locally.

## Refit from scratch

```bash
JOBS=5 bash experiments/reliability/reproduce.sh
python experiments/reliability/figures.py
```

The first command checks feasibility, trains 30 models, estimates the mechanical control, scores the frozen predictions, runs the exploratory probes, checks the outputs and compares seven CSV files with the archive. Use JOBS=1 for lower memory use. The default scratch directory is .physical-jepa-cache/reliability. Supply another directory as the first positional argument. The figure command reads the archived tables and writes the vector figure and numerical macros under paper. Rebuild the [complete manuscript](../../README.md#reproduce-the-memory-study) including the earlier figures.

## Replay the optional companion archive

The archive contains only 30 CPU state dictionaries and their size and checksum table. Place it in the repository root or pass its path. The file SHA-256 is `55f416f94ee1d5729965714bde0d3e96bf5f8a9fdc9cc21d12e203888db9b0b6`.

```bash
bash experiments/reliability/replay.sh Physical-JEPA-Reliability-Frozen.zip
```

The replay checks the hashes against the repository and recomputes all seven tables in a temporary directory. A full retrain and this archive replay matched on the original machine. Comparisons are deliberately byte-level. Different numerical libraries, serialization versions or CPUs can change the bytes. This is repeatability on one stack.

## Implementation and columns

- **dynamics.py** supplies paired sensor histories and independent training references. It reuses the previous data structure and action schedules. Neural inputs contain a centered trace residual against a fixed nominal open-spring response and the two command magnitudes. Only measurements from other pairs are inputs at inference.
- **identify.py** recovers the nuisance combinations, solves for extremal settings and verifies the forward response. It writes feasibility.csv. Clean extrema supply evaluator labels for the two intermediate histories. The learning code never calls the label calculation.
- **fit.py** implements the full prediction, matched controls and a path-context adaptation of [Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html) by Garnelo et al. (ICML 2018). The latter averages encoded ordered paths, conditions on each query and fits a diagonal Gaussian in the same target space by negative log likelihood. This is a local implementation of a published baseline. No third-party weights were loaded. The two older predictors are imported from the preload study. Batches and random seeds are paired across methods.
- **mechanical.py** fits the known two-spring law. It profiles out one additive offset per edge and uses two starting points for twelve bounded damped Gauss–Newton steps each. A quadratic penalty matches the variance of the uniform setting boxes. This control is a regularized point estimate. It is neither an oracle nor exact Bayesian inference.
- **score_panel.py** writes weights.csv with file hashes and parameter counts, fits.csv for each fit, scores.csv for means and effects.csv for crossed paired differences. In the paired rows, positive gain means reference minus candidate. In the within_pair rows it means ambiguous minus resolved for the named model, including signed coverage differences. A smaller coverage value is not inherently better. Columns a0 through a7 are trajectory MSE by ascending query, measured in mm². Width is the full terminal interval in mm. The interval multiplier is the 923rd smallest absolute standardized residual of 1,024 calibration examples, with a choice of one multiplier per model, fit and layout. The two intermediate views use the same multiplier. Blank cells mark quantities that do not apply. Seed zero marks the deterministic point estimate.
- **probe.py** writes probe_fits.csv and probes.csv after the primary development run. The rank statistic counts ties as one half. Only these readouts use privileged labels from an additional training sample. The negative standard deviations are used directly without a probe.
- **check.py** verifies hashes, the raw-to-summary aggregation, missing target pair, shared noise, the 11 control derivatives, masking, order invariance, the empirical energy score via unordered sample pairs and the calibration order statistic. These checks complement the clean replay and ODE comparisons in identify.py.
