#!/usr/bin/env bash
# Run in a temporary project so a failed replay cannot overwrite the reference CSVs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
root="$(pwd)"
src="$(cd "${1:-Physical-JEPA-Transfer-Frozen}" && pwd)"
python experiments/package_transfer.py --verify "$src"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
cp -R experiments research "$tmp"
mkdir -p "$tmp/results/v2" "$tmp/width" "$tmp/transfer"
cp "$src"/width/*.pt "$tmp/width/"
cp "$src"/transfer/*.pt "$tmp/transfer/"
cd "$tmp"
python experiments/width_train.py prepare --cache width
python experiments/width_train.py test --cache width
for stage in dev test; do
    python experiments/width_score.py "$stage" --cache width
done
python experiments/path_bound.py --cache width
python experiments/transfer_worlds.py --cache transfer
for stage in dev test; do
    python experiments/transfer_score.py --split "$stage" --cache transfer
done
python experiments/swap_audit.py --cache transfer
python experiments/check_transfer.py --cache transfer
python experiments/decision_audit.py --cache transfer
for name in dev_effects dev_fits test_effects test_fits paths transfer_design transfer_dev_hashes \
    transfer_dev_models transfer_dev_scores transfer_effects transfer_numerics transfer_test_hashes \
    transfer_test_models transfer_test_scores swaps swap_effects score_check decision_check; do
    cmp "results/v2/$name.csv" "$root/results/v2/$name.csv"
    echo "Match $name.csv"
done
