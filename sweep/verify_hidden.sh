#!/usr/bin/env bash
# Optional argument supplies the original, version-pinned evaluator CSV directory.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if (( $# > 1 )); then echo 'Expected zero or one evaluator directory' >&2; exit 2; fi
if (( $# == 1 )); then folder=$(realpath "$1"); fi
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_hidden_state test_body_reference
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python hidden_state.py "$work"
for file in hidden/analytical*.csv; do cmp "$file" "$work/${file##*/}"; done
if (( $# == 1 )); then
    python ladder_audit.py "$folder" "$work"
    diff -r hidden "$work"
    python body_reference.py "$folder" "$work/body_reference.csv"
    cmp body_reference.csv "$work/body_reference.csv"
    echo 'Reduced fixture diagnostics reproduced using the pinned engineering inputs.'
fi
echo 'Synthetic memory controls reproduced. No robot release.'
