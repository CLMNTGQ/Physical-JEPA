#!/usr/bin/env bash
# No cache needed for the physical comparison. --cache adds the EMA evaluation.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
args=()
files=(summary fits patterns)
if [[ $# -ne 0 ]]; then
    [[ $# -eq 2 && $1 == --cache ]] || { echo "Use [--cache CACHE]" >&2; exit 2; }
    args=(--cache "$(realpath "$2")")
    files+=(latent)
fi
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
bash verify.sh --network
python -m unittest -v test_command_routing
python command_routing.py --out "$tmp" "${args[@]}"
for name in "${files[@]}"; do
    cmp "routing/$name.csv" "$tmp/$name.csv"
    echo "Reproduced routing/$name.csv"
done
