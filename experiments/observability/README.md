# Which action consequences are identifiable?

This is the P0/P1 simulation diagnostic of [direction A](../../research/direction-a.md).
The [construction and decision rule](https://github.com/CLMNTGQ/Physical-JEPA/blob/41aea5c71063cc52fc1a0d44374220dc5eb98dc5/research/action-limits.md) precede the simulation. The same 1,024 families enter every comparison. There are no optimizer steps or learned candidates here.

## Reproduce from the repository root

Use the [project installation](../../README.md#run-the-study). The simulation reuses the platform, generator and costs from the earlier studies, which import PyTorch. Use CPU float64 arrays for the pilot. The only frozen projection data are included.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/observability/action_pilot.py
python experiments/observability/verify.py
git diff -- results/observability
python experiments/observability/figures.py
(cd paper && pdflatex -interaction=nonstopmode -halt-on-error action-limits.tex)
```

Both numerical scripts take `--out /path/to/alternative/directory`. The plotting command uses the versioned CSVs and writes into `paper` unless given `--figures`. Do not disable assertions. The supplied [projection](projection.json) contains exactly `w` and `unit` from the previous frozen `platform-ref.npz`. The optional `verify.py --ref /path/to/platform-ref.npz` checks equality to that artifact on the same numerical stack. The original source is `reference('platform', ridge=.01)` in [benchmark.py](../evidence/benchmark.py). Only differences of embeddings are evaluated, so per-action centering cancels. The two diagnostic actions have no fitted action means.

## What crosses the prediction boundary

- [design.py](design.py) uses the existing platform matrices, seed 618230, fresh log gain on the second drive, matched layouts and Gaussian sensor noise. Each family has one independent 16-coordinate goal and two equally likely signs. All nine records reset to rest. Each has two position traces of length eight. Identities are local and equality is meaningful. Target pair, sign, compensation, reliability, physical matrices, alternative layouts and task goals are absent from `Memory`.
- [controls.py](controls.py) knows the drag law and the pulse. It estimates the drive by projection onto a radial time profile and interpolation on a fixed grid. It recovers one transfer per route using the inverse of its middle response. All routes have a first axial observation. Two have a lateral one. The second axial reading, where present, is unused by these estimators. `prefer_C` averages the three first axial estimates and takes the lateral estimate of the unique reference when available, otherwise averaging the shared sources. `shared` uses only the first two paths and only their measured directions. `mean` averages the two rendered trajectories with a common axial estimate. The two graph rules return binary flags only.
- [action_pilot.py](action_pilot.py) keeps both worlds private to the evaluator and scores each prediction against the physical response and its frozen projection. Regret uses the original eight commands after the predictions are fixed. Score differences use the same family, with signs averaged before forming a contrast. All 95% intervals are descriptive normal approximations across families.
- [verify.py](verify.py) independently integrates scalar speeds, reconstructs the unknown-reference alternatives from end positions, checks the posterior calculation by quadrature, relabels the graph and permutes routes. The endpoint check uses the known hypothesis of exactly one clean reference and the same integration step as the data. This additional check is separate from the primary point predictors.

## Reading the [outputs](../../results/observability)

| File | Meaning |
| --- | --- |
| `actions.csv` | Axial and lateral probes for scoring only, then eight oblique actions. Raw and latent MSE floors at a collision. |
| `choice.csv` | Count of changed optima, collision regret floor, conditional mean and hashes. |
| `inputs.csv` | SHA-256 hashes of all allowed arrays for the two signs at full cancellation. Hash each array in C order, concatenated in `Memory` order. |
| `bounds.csv` | Equality counts and graph flags. Oracle sign error and expected conditional variance given two possible worlds. The regret column gives only the exact-collision bound, zero elsewhere. |
| `scores.csv` | One row per setting, layout, noise condition and control. `response` projects the predicted twin difference onto the true lateral difference and divides by its squared norm. It is a signed slope, not an accuracy. Fractions use the mean lateral collision floor in the same space. |
| `effects.csv` | Redundant loss minus the specified comparison. Positive values favor the replacement. |
| `integration.csv` | New clean and noisy histories plus target trajectories at nominal and half step. Keep the estimator at its nominal step and the goals fixed. |

Numeric cases refer to the fraction of cancellation on the shared reference. `continuous` uses one uniform draw per family. `separate_bad` puts cancellation on C only. `unknown` gives the two observed surfaces opposite offsets and hides which one transfers. `target_only` modifies only the unobserved pair. `clean` in output tables means zero sensor noise and permits a biased reference.

A posterior floor for Gaussian noise with separation `d` uses the exact identity
$4\mathbb E[p(1-p)]=\exp(-d^2/8)\mathbb E[\mathrm{sech}(dZ/2)]$ for standard normal $Z$. This follows by integrating the posterior variance against the two-component mixture centred at the midpoint. Integrate over $|Z|\le 9$ by trapezoids of width .005. At $d\ge80$ the exponential is below float64 range. Zero there denotes numerical underflow.
