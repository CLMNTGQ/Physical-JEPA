#!/usr/bin/env bash
# Full CPU reproduction. Optional first argument is the independent MuJoCo results directory.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
args=()
if [[ $# -gt 0 ]]; then args=(--bench "$(realpath "$1")"); fi
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_pilot ident_test
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/forecasts" "$work/results"
python numerics.py "$work/results" "${args[@]}"
if [[ $# -eq 0 ]]; then
    head -4 results/numerics.csv | cmp - "$work/results/numerics.csv"
    echo "MuJoCo cross-check omitted. Pass its results directory to include it."
else
    cmp results/numerics.csv "$work/results/numerics.csv"
    python bench_grid.py "${args[1]}" "$work/results"
    cmp results/bench_grid.csv "$work/results/bench_grid.csv"
fi
python ident_check.py "$work/ident"
python ident_pairs.py "$work/ident"
python ident_single.py "$work/ident"
diff -r ident_results "$work/ident"
pids=()
for seed in 1501 1502 1503; do
    (python forecast.py "$work/forecasts" "$seed" &&
     python matched.py "$work/forecasts" --seed "$seed" &&
     python robustness.py "$work/forecasts" --seed "$seed") &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python score.py "$work/forecasts" "$work/results"
python matched.py "$work/forecasts" --score "$work/results"
python robustness.py "$work/forecasts" --score "$work/results"
python horizons.py "$work/forecasts" "$work/results"
diff -r --exclude=numerics.csv --exclude=bench_grid.csv results "$work/results"
echo "All prediction and comparison tables reproduced."
