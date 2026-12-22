#!/usr/bin/env bash
# From the project root. Supply a verified cache or replay every family from the pinned assets.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src=$(realpath "${2:?use --cache CACHE or --assets ASSETS}")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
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
bash verify.sh --network
python -m unittest -v test_readout test_action_contrasts test_response
for study in readout action_contrasts response; do
    mkdir -p "$tmp/$study"
    python "$study.py" --cache "$cache" --out "$tmp/$study"
done
python reader_space.py --cache "$cache" --scores "$tmp/response/scores.csv" --out "$tmp/response/reader.csv"
for file in {readout,action_contrasts,response}/*.csv; do
    cmp "$file" "$tmp/$file"
done
echo 'The three development studies match their archived tables.'
