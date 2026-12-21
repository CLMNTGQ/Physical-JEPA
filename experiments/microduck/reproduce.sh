#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=${MUJOCO_GL:-egl}
code=experiments/microduck
root=${ROOT:-.physical-jepa-cache/microduck}
assets=${ASSETS:-.physical-jepa-cache/assets}
out=${OUT:-results/microduck}
fig=${FIGURES:-paper/figures}
mkdir -p "$out" "$root" "$fig"
case "${1:-run}" in
  run)
    bash "$code/fetch.sh" "$assets"
    python "$code/bank.py" --assets "$assets" --bank "$root/families" --jobs "${JOBS:-4}"
    python "$code/check.py" --assets "$assets" --root "$root"
    python "$code/render.py" --assets "$assets" --bank "$root/families" --out "$root/visual"
    python "$code/render.py" --assets "$assets" --bank "$root/families" --out "$root/frames" --example 320
    python "$code/figures.py" --root "$root" --out "$fig"
    python "$code/train.py" --root "$root"
    ;;
  score)
    (cd "$root" && sha256sum --quiet -c SHA256SUMS)
    ;;
  *) echo 'Use run or score' >&2; exit 2;;
esac
for script in evaluate diagnostics transfer value; do
  python "$code/$script.py" --root "$root" --out "$out"
done
python "$code/plot.py" --root "$root" --out "$out" --fig "$fig"
