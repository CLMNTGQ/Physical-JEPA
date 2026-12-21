#!/usr/bin/env bash
# Run from the repository root. Never overwrite the checked-in comparison.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=experiments/reliability
out=${1:-.physical-jepa-cache/reliability}
mkdir -p "$out/tables"
python "$d/identify.py" --out "$out/tables"
python "$d/fit.py" --cache "$out/weights" --jobs "${JOBS:-3}"
python "$d/score_panel.py" --cache "$out/weights" --out "$out/tables"
python "$d/probe.py" --cache "$out/weights" --out "$out/tables"
python "$d/check.py" --cache "$out/weights" --source "$out/tables"
diff -qr results/reliability "$out/tables"
