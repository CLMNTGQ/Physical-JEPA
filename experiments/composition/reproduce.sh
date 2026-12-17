#!/usr/bin/env bash
# Full CPU run from the project root. Reruns replace only the composition tables.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cache="${COMPOSITION_CACHE:-.physical-jepa-cache/composition}"
jobs="${JOBS:-5}"
python experiments/composition/fit.py --cache "$cache" --jobs "$jobs" --end 3
python experiments/composition/score.py --cache "$cache" --split dev
python experiments/composition/pairs.py --cache "$cache" --split dev
python experiments/composition/fit.py --cache "$cache" --jobs "$jobs" --begin 3 --end 15
python experiments/composition/score.py --cache "$cache" --split test
python experiments/composition/pairs.py --cache "$cache" --split test
python experiments/composition/relocation.py --cache "$cache"
python experiments/composition/verify.py --cache "$cache"
python experiments/composition/sensitivity.py --cache "$cache" --jobs 2
