#!/usr/bin/env bash
# Run from either checkout, without external assets or a second checkout.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'import sys; sys.exit(int(not __debug__))'
sha256sum --quiet -c SHA256SUMS
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
python physical.py bank "$out"
python forecast_score.py bank "$out" results/{baseline,jepa,paired_jepa,fixed_teacher,direct_xy}.npz
cp results/frontier.csv "$out/"
python audit.py bank "$out"
python joint.py "$out" "$out"
for file in "$out"/*.csv; do
    cmp "$file" "results/${file##*/}"
done
echo 'Frozen score, independent checks and joint grid reproduced.'
if [[ ${1:-} == "--network" ]]; then
    python test_sensor.py
    python infer.py --verify
fi
