#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
src="${1:-Physical-JEPA-Evidence-Frozen}"
python experiments/evidence/bundle.py --verify "$src"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/cache" "$tmp/results"
cp "$src"/*.pt "$tmp/cache/"
cp -R experiments "$tmp/"
EVIDENCE_CACHE="$tmp/cache" bash "$tmp/experiments/evidence/reproduce.sh" --skip-training
diff -r results/evidence "$tmp/results/evidence"
echo "All saved evidence tables replayed exactly."
