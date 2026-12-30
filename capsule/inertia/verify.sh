#!/usr/bin/env bash
# Full replay by default. Optionally point at matching mode_test models and sealed predictions.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sha256sum --quiet -c SHA256SUMS
python -m unittest -v
if (( $# == 0 )); then
    models="$work/models"
    sealed="$work/sealed"
    for seed in {1801..1806}; do
        python ../../mode_test/learner.py "$models" "$seed" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    python ../../mode_test/predict.py "$models"
    python ../seal_forecasts.py "$models" "$sealed"
elif (( $# == 2 )); then
    models=$1
    sealed=$2
else
    echo "Expected either no arguments or two absolute directories" >&2
    exit 2
fi
cmp ../results/predictions.csv "$sealed/predictions.csv"
dest="$work/results"
mkdir "$dest"
python signs.py "$sealed" "$dest"
python reopen.py "$models" "$work/operator"
cp "$work/operator/frozen.csv" "$dest/"
python mass_scores.py "$sealed" "$work/operator" "$dest"
python paired_open.py "$models" "$work/pairs"
cp "$work/pairs/paired.csv" "$dest/"
python paired_scores.py "$work/pairs" "$dest"
python curve_open.py "$models" "$work/operator" "$work/curves"
cp "$work/curves/curve_hashes.csv" "$dest/"
python curve_scores.py "$work/curves" "$work/operator" "$dest"
python fidelity.py "$models" "$work/operator" "$dest"
diff -r results "$dest"
echo "Verified all inertia and functional coding results."
