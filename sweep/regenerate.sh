#!/usr/bin/env bash
# Pass an empty work directory and a regenerated or verified frozen MicroDuck training bank.
set -euo pipefail
cd "$(dirname "$0")/.."
work=${1:?Use a work directory outside sweep}
training=${2:?Use the microduck directory containing families and fits}
assets=${ASSETS:-.physical-jepa-cache/assets}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
bash experiments/microduck/fetch.sh "$assets"
python sweep/integrate.py --assets "$assets" --out "$work/raw" --jobs "${JOBS:-4}" --sources
mkdir -p "$work/control" "$work/results"
python sweep/physical.py "$work/raw/compact" "$work/results"
python sweep/predictions.py --root "$training" --raw "$work/raw" --out "$work/results"
python sweep/forecast_score.py "$work/raw/compact" "$work/control" "$work/results/baseline.npz"
python sweep/test_sensor.py
python sweep/sensor_jepa.py --root "$training" --raw "$work/raw" --out "$work/results" --checkpoints "$work/checkpoints"
python sweep/forecast_score.py "$work/raw/compact" "$work/results" "$work"/results/{baseline,jepa,paired_jepa,fixed_teacher,direct_xy}.npz
for f in physical training loss summary models fits; do cmp "$work/results/$f.csv" "sweep/results/$f.csv"; done
python sweep/infer.py --root "$training" --export "$work/checkpoints" --out "$work/weights" --verify
