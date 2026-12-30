#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_pairs
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python score_pairs.py "$work"
python check_pairs.py "$work"
diff -r results "$work"
