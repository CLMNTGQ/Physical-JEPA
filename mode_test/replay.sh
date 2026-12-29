#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
pids=()
for seed in {1801..1806}; do
    python learner.py "$work/models" "$seed" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python predict.py "$work/models"
python evaluate.py "$work/models" "$work/results"
python latent.py "$work/models" "$work/latent_results"
diff -r results "$work/results"
diff -r latent_results "$work/latent_results"
python audit.py "$work/models" "$work/threshold.csv" "$@"
diff threshold.csv "$work/threshold.csv"
