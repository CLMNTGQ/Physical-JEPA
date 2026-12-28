#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
input=$(realpath "${1:?Pass the Demiurge results/ramp/runs.csv path}")
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_ramp_control
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python ramp_control.py "$input" "$work/scores.csv"
cmp ramp_control.csv "$work/scores.csv"
echo 'All three mechanical controls reproduced from the pinned ramp table.'
