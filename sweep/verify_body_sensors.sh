#!/usr/bin/env bash
# Optional argument is the directory of pinned rigid-floor evaluator tables.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if (( $# > 1 )); then echo 'Expected zero or one evaluator directory' >&2; exit 2; fi
if (( $# == 1 )); then folder=$(realpath "$1"); fi
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_body_sensors
if (( $# == 1 )); then
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    python body_sensors.py "$folder" "$work"
    python body_command.py "$folder" "$work"
    diff -r body_sensors "$work"
    echo 'Exposed MicroDuck sensor diagnostics reproduced. Robot study remains closed.'
fi
