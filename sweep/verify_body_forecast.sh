#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
folder=$(realpath "${1:?Pass the Demiurge results/body directory}")
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_body_forecast
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python body_forecast.py "$folder" "$work"
diff -r body_forecast "$work"
