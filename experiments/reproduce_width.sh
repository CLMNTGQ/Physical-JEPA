#!/usr/bin/env bash
# An optional first argument points to the original study's extracted cache.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs="${JOBS:-4}"
cache="${WIDTH_CACHE:-.physical-jepa-cache/width}"
source_cache="${1:-.physical-jepa-cache}"
if [[ ! -f "$source_cache/grasp-cross-0.pt" ]]; then
    python experiments/fit_mechanics.py --cache "$source_cache" --jobs "$jobs"
fi
python experiments/width_train.py archive --cache "$cache" --jobs "$jobs"
python experiments/width_score.py archive --cache "$cache" --archive "$source_cache" --jobs "$jobs"
python experiments/width_train.py prepare --cache "$cache" --jobs "$jobs"
python experiments/width_train.py train --cache "$cache" --jobs "$jobs"
python experiments/width_score.py dev --cache "$cache" --jobs "$jobs"
python experiments/width_train.py test --cache "$cache" --jobs "$jobs"
python experiments/width_score.py test --cache "$cache" --jobs "$jobs"
python experiments/path_bound.py --cache "$cache"
python experiments/direct_bound.py --cache "$cache" --jobs "$jobs"
