#!/usr/bin/env bash
# Full CPU replay. Run from a checkout containing fixtures/ and mode_test/.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sha256sum --quiet -c SHA256SUMS
python -m unittest -v
for seed in {1801..1806}; do
    python ../mode_test/learner.py "$work/models" "$seed" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python ../mode_test/predict.py "$work/models"
python seal_forecasts.py "$work/models" "$work/sealed"
python score_capsule.py "$work/sealed" "$work/results"
python partner.py "$work/sealed" "$work/results"
python by_law.py "$work/sealed" "$work/results"
cp "$work/sealed/"*.csv "$work/results/"
diff -r results "$work/results"
python export_demo.py "$work/models" "$work/demo"
cmp messages.json "$work/demo/messages.json"
cmp shared.npz "$work/demo/shared.npz"
echo "Verified full capsule replay."
