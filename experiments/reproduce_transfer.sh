#!/usr/bin/env bash
# Full pilot, development choice, sealed transfer test, then post hoc checks.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs="${JOBS:-4}"
cache="${TRANSFER_CACHE:-.physical-jepa-cache/transfer}"
python experiments/transfer_worlds.py --cache "$cache"
python experiments/transfer_model.py --cache "$cache" --jobs "$jobs" --start 0 --stop 6
python experiments/transfer_score.py --cache "$cache" --split dev
seeds="$(python -c 'import csv; print(next(csv.DictReader(open("results/v2/transfer_design.csv")))["seeds"])')"
python experiments/transfer_model.py --cache "$cache" --jobs "$jobs" --start 6 --stop "$seeds"
python experiments/transfer_score.py --cache "$cache" --split test
python experiments/swap_audit.py --cache "$cache"
python experiments/check_transfer.py --cache "$cache"
python experiments/decision_audit.py --cache "$cache"
