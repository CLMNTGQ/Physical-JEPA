#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cache=$(realpath "${1:?Pass the verified historical teacher replay directory}")
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_amplitude
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python amplitude.py "$cache" "$work"
diff -r amplitude "$work"
