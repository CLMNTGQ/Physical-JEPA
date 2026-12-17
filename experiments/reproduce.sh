#!/usr/bin/env bash
# Run with bash experiments/reproduce.sh from a checkout. Original pilot outputs
# are regenerated. Model snapshots and auxiliary arrays stay in the local cache.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs="${JOBS:-4}"
cache="${CACHE:-.physical-jepa-cache}"
mkdir -p results "$cache"
python research/check_identities.py
python research/check_capacity.py
python experiments/exact.py
python experiments/finite.py --jobs "$jobs"
for extra in profile free start; do
    python experiments/finite.py --mode "$extra" --jobs "$jobs"
done
python experiments/order.py --jobs "$jobs"
python experiments/order_stats.py
python experiments/fit_mechanics.py --cache "$cache" --jobs "$jobs"
python experiments/evaluate.py --cache "$cache" --split dev
python experiments/evaluate.py --cache "$cache" --split test
python experiments/flow.py
python experiments/certificate.py --jobs "$jobs"
python experiments/substitute.py --cache "$cache"
python experiments/report.py
python experiments/demo.py --cache "$cache"
