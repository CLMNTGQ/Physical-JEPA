#!/usr/bin/env bash
# Usage from the repository root
# bash sweep/verify_switch.sh --cache CONSTANT_DIR SWITCH_DIR
# bash sweep/verify_switch.sh --assets ASSET_DIR
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
case "${1:-}" in
    --cache)
        prefix=$(realpath "${2:?Missing constant cache}")
        suffix=$(realpath "${3:?Missing switch cache}")
        ;;
    --assets)
        assets=$(realpath "${2:?Missing asset directory}")
        prefix="$tmp/constants"
        suffix="$tmp/switches"
        ;;
    *) echo "Use --cache CONSTANT_DIR SWITCH_DIR or --assets ASSET_DIR" >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
bash verify.sh --network
python -m unittest -v test_switch_forecast test_body
if [[ "$1" == "--assets" ]]; then
    mkdir "$prefix"
    python - "$assets" "$prefix" <<'PY'
import sys
from pathlib import Path
import numpy as np
from readout import verified
from teacher_replay import FULL

if __name__ == "__main__":
    for f, x in zip(FULL, verified(None, Path(sys.argv[1]), 2), strict=True):
        np.save(Path(sys.argv[2]) / f"{f}.npy", x)
PY
    python switch_replay.py --prefix "$prefix" --assets "$assets" --out "$suffix"
fi
python switch_forecast.py --prefix "$prefix" --suffix "$suffix" --out "$tmp/score"
diff -r switch "$tmp/score"
python switch_scale.py --prefix "$prefix" --suffix "$suffix" --out "$tmp/scaled"
diff -r switch_scale "$tmp/scaled"
python check_switch_scale.py "$tmp/scaled"
python body.py --prefix "$prefix" --suffix "$suffix" --out "$tmp/body"
diff -r body "$tmp/body"
echo "Body and floor comparisons reproduced."
echo "All 32 families passed sensor integrity checks. Original and calibrated tables reproduced."
