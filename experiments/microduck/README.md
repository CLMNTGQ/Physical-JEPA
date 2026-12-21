# MicroDuck in MuJoCo

This directory provides the original simulation and fixed-PCA benchmark. The [trained sensor JEPA and shared floor sweep](../../sweep/README.md) use its training families and simulator. The [recurrent core](jepa.py) has separate smoke tests. It starts with the walking controller and ends with the held-out development tables. There is no spring, planar dynamics fallback or hand-authored gait. Use [the design](../../research/microduck-design.md), [results](../../research/microduck-results.md) and [manuscript](../../paper/main.pdf) with this revision.

## Run on CPU

The recorded stack used Linux x86-64, Python 3.12.16 and the CPU build of PyTorch. Provide a working EGL driver (Mesa software rendering works), curl, GNU tar and sha256sum. The native MuJoCo viewer is unnecessary. From the repository root, use a fresh directory for each change of simulator, settings or input layouts.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/microduck/requirements.txt
JOBS=4 bash experiments/microduck/reproduce.sh
git diff -- results/microduck
(cd paper && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

The first run downloads the two pinned source archives and the policy with [checksum verification](fetch.sh). Assets default to `.physical-jepa-cache/assets`. The new bank, rendered observations and weights live in `.physical-jepa-cache/microduck`. Set ASSETS, ROOT, OUT or FIGURES to override these paths. A partially completed bank can resume in the same directory. Reusing an old directory across protocols is unsafe. Always compare the 448 family hashes against [families.csv](../../results/microduck/families.csv). Floating point operations and EGL pixels can vary between platforms. No GPU is required.

To rescore the optional frozen data, unpack the archive and run the following from the repository root. This verifies checksums and uses the frozen histories and weights. It skips simulation, mesh downloads and optimization. To regenerate the color plates, fetch the assets and use render.py with --example 320 followed by figures.py. The scorer loads PyTorch state dictionaries with weights_only enabled.

```bash
unzip Physical-JEPA-MicroDuck-Frozen.zip -d .physical-jepa-cache/
ROOT=.physical-jepa-cache/microduck bash experiments/microduck/reproduce.sh score
git diff -- results/microduck
```

## Audit map

| File | Role |
| --- | --- |
| [simulator.py](simulator.py) | Load the Pollen ground-contact model, create two adjoining boxes, apply trunk ballast and run the velocity policy with BAM. Save and restore state for action branches. |
| [bank.py](bank.py) | Define body–tile edges, seed each independent start, integrate 70 branches per family, validate twins and store states. |
| [check.py](check.py) | Replay four complete families in a different order. Reverse the order of the surfaces. Check disjoint branch indices and mask all query records. |
| [memory.py](memory.py) | Select histories, separate labels, fit training-only scales and the target projection. |
| [train.py](train.py) | Fit six predictors for each of five initializations. Use 420 updates with batch size 48 and no checkpoint selection. |
| [evaluate.py](evaluate.py) | Score the joint forecasts, simple alternatives, dependence, route lengths, calibration and paired differences. |
| [diagnostics.py](diagnostics.py) | Check contact exposure, identical histories, transfer under surface switches, measured noise sensitivity and material effects. |
| [render.py](render.py), [figures.py](figures.py), [plot.py](plot.py) | Replay saved qpos values, render sensor controls and build the paper figures. |
| [transfer.py](transfer.py) | Compare representation widths, substitution, frozen and refitted cost decoders at two horizons on the same movements. |
| [value.py](value.py) | Estimate the two-surface value of perfect information with a privileged evaluator. No target probe is executed. |

## Physical conditions and branch layout

Family IDs 0–255 train the representations. Families 256–319 calibrate the intervals or fit a cost readout for a separate experiment. IDs 320–447 are held-out development families. An index never straddles partitions. The primary models receive 18 records across three paths. A record is a 1.6 s simulated trajectory on another load–tile pair. The query branch is absent at inference. The gait controller naturally closes its own feedback loop as it walks. The offline forecaster never observes that loop on its target pair.

Each bank file contains a scalar family identifier, float32 traces of shape (70,8,26), int16 first-hit ticks, minimum vertical alignment and float64 poses of shape (70,8,22). The raw content hash concatenates arrays in sorted key order. KEYS in bank.py gives the edge, material and command of every row. Each edge has its own reset with shared family voltage and distance. Material variants and commands on that edge fork from the identical full state. The hit field gives the first 20 ms window containing a 5 ms foot contact, or 81 for no hit. MuJoCo derived quantities are sampled after the fourth step, so positions and IMU can refer to dynamics one 5 ms step before the stored post-integration qpos. No episode was censored.

Channels 0–5 are displacement in the initial heading frame (m), roll, pitch and relative yaw (rad). Channels 6–25 are gyro (rad/s), accelerometer (m/s²) and 14 joint offsets (rad). Only the latter 20 channels enter the main history encoder. Time samples are taken every 0.2 s. The primary training target includes all 26 channels, including privileged pose. This is a simulation-supervised forecast. No physical setting, material color or contact flag enters the network.

The launch box has the same contact settings as target A. The far box on each *reference* route differs from A and B. The held-out combination is the loaded robot on that two-box scene, including the seam. It is not a claim that the robot has never touched material A. The first 32 records of an abandoned setup with an identical far reference were excluded before fitting. Regeneration starts at family 0 with the corrected reference. The design commit preceded this repair.

## Sources and attribution

* [Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf) supplies robot geometry, inertials, joint model and inference code. [velstand v10](https://huggingface.co/pollen-robotics/microduck-policies/tree/v10) runs in ONNX Runtime. [Rhoban BAM](https://github.com/Rhoban/bam/tree/7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec) supplies the actuator simulation. These external files stay outside this repository.
* MicroDuck meshes © Pollen Robotics, unmodified. Rendered MicroDuck images in this project and the associated visual observations are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The scene, tile colors, camera and annotations are project additions. Gray visual observations keep the material appearance constant.
* The baseline physical settings follow [Probe-or-Step at the inspected revision](https://github.com/CLMNTGQ/probe-or-step/tree/4a4796e710e795c8fb3599c0a7a5bb3cfc6e6acb/experiments/microduck). The two evaluations use separate seeds and contracts.

## Projection audit

The [development report](../../research/projection-audit.md) uses the frozen bank and fits after the original score replay. Run from the repository root with the documented CPU environment. The first command only needs NumPy, Matplotlib and the checked-in prediction and projection rows. It verifies all 64 command-time summaries and rebuilds the figure. The remaining commands check the full archive, regenerate the seven tables and compare all eight outputs.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/microduck/projection_check.py
root=.physical-jepa-cache/microduck
(cd "$root" && sha256sum --quiet -c SHA256SUMS)
tmp=$(mktemp -d)
python experiments/microduck/projection_audit.py --root "$root" --out "$tmp"
python experiments/microduck/projection_check.py "$tmp"
for file in "$tmp"/projection*; do cmp "$file" "results/microduck/$(basename "$file")" || exit 1; done
```

[Manifest](../../research/projection-manifest.json) records the source revisions, settings, exposed resets, and digests for both the original replay and this audit. Preserve the compressed file as gzip. Widths other than 16 have no fitted predictions. The procedure reconstructs the original closed-form ridge from training histories. It performs no parameter search or neural optimization.
