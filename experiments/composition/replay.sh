#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
root="$(pwd)"
src="$(cd "${1:-Physical-JEPA-Memory-Frozen}" && pwd)"
python experiments/composition/bundle.py --verify "$src"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
cp -R experiments "$tmp"
mkdir -p "$tmp/cache" "$tmp/results/composition"
cp "$src"/*.pt "$src"/*.npz "$tmp/cache/"
cd "$tmp"
for split in dev test; do
    python experiments/composition/score.py --cache cache --split "$split"
    python experiments/composition/pairs.py --cache cache --split "$split"
done
python experiments/composition/relocation.py --cache cache
python experiments/composition/verify.py --cache cache
python experiments/composition/sensitivity.py --cache cache --jobs 2
diff -qr "$root/results/composition" results/composition
echo "All composition tables match the reference checkout."
