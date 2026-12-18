#!/usr/bin/env bash
# Rebuild the evidence tables. To replay frozen weights use replay.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cache="${EVIDENCE_CACHE:-.physical-jepa-cache/evidence}"
jobs="${JOBS:-5}"
here=experiments/evidence
python "$here/pilot.py"
python "$here/disagreement.py"
for split in dev test; do
    if [[ "${1:-}" != --skip-training ]]; then
        python "$here/evidence_net.py" --cache "$cache" --split "$split" --jobs "$jobs"
    else
        python - "$here" "$cache" "$split" <<'PY'
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from evidence_net import DEV, TEST, DOMAINS, inputs
for d in DOMAINS:
    for pop in (DEV if sys.argv[3] == 'dev' else TEST):
        np.savez(Path(sys.argv[2])/f'{d}-{pop}.npz', **inputs(d, pop))
PY
    fi
    if [[ "$split" == dev ]]; then
        python "$here/evidence_score.py" --cache "$cache" --split initial_dev --jobs "$jobs"
    fi
    python "$here/evidence_score.py" --cache "$cache" --split "$split" --jobs "$jobs"
done
python "$here/inference.py" --cache "$cache"
python "$here/verify.py" --cache "$cache"
