#!/usr/bin/env bash
# From the repository root with a verified archive or pinned MicroDuck assets.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src=$(realpath "${2:?use --cache CACHE or --assets ASSETS}")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c SHA256SUMS
case "$1" in
    --cache) cache="$src" ;;
    --assets)
        cache="$tmp/cache"
        mkdir -p "$cache"
        python - "$src" "$cache" <<'PY'
import sys
from pathlib import Path
import numpy as np
from readout import verified
from teacher_replay import FULL

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for f, y in zip(FULL, verified(None, Path(sys.argv[1]), 2), strict=True):
        np.save(Path(sys.argv[2]) / f"{f}.npy", y)
PY
        ;;
    *) echo "Use --cache CACHE or --assets ASSETS" >&2; exit 2 ;;
esac
python -m unittest -v test_pilot_contract test_centred
python geometry.py --cache "$cache" --out "$tmp"
cmp geometry.csv "$tmp/geometry.csv"
cmp retrieval.csv "$tmp/retrieval.csv"
python interaction.py --cache "$cache" --out "$tmp/score"
diff -r interaction "$tmp/score"
echo "Historical interaction diagnostics reproduced. The corrected simulator pilot remains separate."
