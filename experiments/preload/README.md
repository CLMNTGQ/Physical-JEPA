# Reproduce P1c and P1d

[Prospective study](../../research/preload-lock.md) · [Theory](../../research/preload-theory.md) · [Results and decision](../../research/preload-results.md) · [Reference tables](../../results/preload)

Run from the root of Physical-JEPA on Linux. All inputs are generated locally. Python 3.12.16 on x86-64, CPU build of PyTorch, one thread per process. Use a fresh environment. No MuJoCo simulation is used here. The other study modules supply the frozen embedding calculation and predictor components.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=experiments/preload
mkdir -p build/preload
python "$d/learn.py" --cache build/preload/weights --jobs 3
python "$d/assess.py" --cache build/preload/weights --out build/preload/tables
python "$d/witness.py" --out build/preload/tables
python "$d/bands.py" --out build/preload/tables
python "$d/readout.py" --cache build/preload/weights --out build/preload/tables
python "$d/check.py" --cache build/preload/weights --out build/preload/tables --full
diff -qr results/preload build/preload/tables
```

Keep Python assertions enabled. Use `--jobs 1` to reduce peak memory. The fast check without `--full` verifies both endpoints for 32 families per layout. Full mode solves 8,192 linear programs. Separate CPU architectures or numerical libraries can cause small differences. The replay comparison checks byte equality on the recorded setup. If using the accompanying frozen archive, skip training and substitute `weights` as the cache. To typeset the note, use a LaTeX installation with Latin Modern, microtype, booktabs, fancyhdr, amsmath, amssymb, xcolor, graphicx, geometry and hyperref.

```bash
python experiments/preload/figures.py --source build/preload/tables --figures build/preload
cp paper/preload.tex build/preload/
(cd build/preload && pdflatex -halt-on-error preload.tex && pdflatex -halt-on-error preload.tex)
```

## What each stage produces

- `plant.py` samples continuous physical settings, constructs the matched histories, permutes local path names and fits the common projection on independent families. Sensor responses are internal force equivalents in N. Multiply by 10 to obtain mm.
- `inverse.py` computes exact clean bounds up to numerical tolerances, realizes their endpoints, selects a single path or integrates the noisy conditional distribution. `learn.py` fits three comparators on each of three training populations. The nine CPU checkpoints are generated outside the repository.
- `assess.py` writes `structure.csv` and `actions.csv` for the noiseless identified sets, `fits.csv` and `scores.csv` for the per-fit and averaged scores, `effects.csv` for paired changes, `quadrature.csv` for 48 versus 96 grid points and `intermediate.csv` for an evaluator-only split. A seed of zero indicates a deterministic control. The prior uses the specified population law of the training distribution. The path forecast is a point, so its zero-width interval has no calibration interpretation.
- `witness.py` writes `shim.csv` for the constructed population reversal and `grazing.csv` for deterministic distances and Gaussian testing calculations. The latter contains analytic repetition ratios, with blank cells for undefined ratios. Neither stress calculation enters the independent primary sample.
- Two exploratory checks were added after seeing the pilot. `bands.py` writes `bands.csv` including the empty-set counts and widths conditional on nonempty sets. `readout.py` writes `readout.csv` for the effect of sending the refined mechanical mean through the same encoder and decoder. They leave the prospective decision unchanged.
- `check.py` checks the analytic trajectories against an absolute-coordinate ODE, the graph extrema against linear programs, a small posterior against enumeration, selected scores, invariance to path order, the stress witnesses and the development criteria. `figures.py` uses schedule constants and tables only.

The study uses no held-out confirmation families. See the [limitations](../../research/preload-results.md) before interpreting the tables.
