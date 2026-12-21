#!/usr/bin/env bash
# Rescore the companion archive into a new temporary directory.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=experiments/reliability
archive=${1:-Physical-JEPA-Reliability-Frozen.zip}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
python -m zipfile -e "$archive" "$out"
cmp results/reliability/weights.csv "$out/weights.csv"
python "$d/check.py" --cache "$out/weights" --source results/reliability
python "$d/identify.py" --out "$out/tables"
python "$d/score_panel.py" --cache "$out/weights" --out "$out/tables"
python "$d/probe.py" --cache "$out/weights" --out "$out/tables"
diff -qr results/reliability "$out/tables"
echo "All seven tables match."
