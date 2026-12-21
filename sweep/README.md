# Study 01 · Can an action-conditioned sensor JEPA predict the floor effect?

[Paper](../paper/main.pdf) · [Architecture and diagnostics](../research/jepa-architecture.md) · [All models](results/summary.csv) · [All initializations](results/fits.csv) · [Action breakdown](results/actions.csv)

**Result on the shared grid.** The paired JEPA has 4.150 mm forward-effect RMSE, versus 4.133 for zero change, 3.979 for ridge and 3.744 for a direct endpoint network. Five of 36 settings favor it over zero on mean squared error, three also over ridge, and none clear the simultaneous zero comparison. These are exploratory endpoint results. The original sensor-weighting energy test remains negative.

### Reproduce

From the repository root with Python 3.12 and NumPy 2.3.5, run `bash sweep/verify.sh` to check hashes, compute all scores from saved forecasts and verify the joint map. With PyTorch 2.8 CPU, run `bash sweep/verify.sh --network` for gradient, EMA, command and isolation checks and to regenerate all five paired-JEPA forecasts from saved inputs and weights. `python sweep/infer.py` prints one [8,2] forecast in mm. No training bank or MuJoCo installation is needed for either replay.

For a new integration and training, follow the [original installation and training instructions](../experiments/microduck/README.md) to create the training archive or verify the pinned archive. Keep regeneration outputs outside the tracked directories. From the repository root run

```bash
bash sweep/regenerate.sh .physical-jepa-cache/sweep .physical-jepa-cache/microduck
```

The two arguments are a new output directory and the original bank containing `families/` and `fits/`. Use the recorded single-thread CPU stack for a byte comparison. All source histories (18 records per query) are in `bank/inputs-*.npz` for the evaluation families. Each training target comes from a training family. The reported fits use the old 256 training families and the original disjoint, exposed development split. The new simulation changes load and contact settings. This is an out-of-distribution check for those weights.

Each `results/*.npz` holds terminal predictions in mm by fit, family, load, candidate tile, action and coordinate. Ridge has one fit. [Training](results/training.csv) and [losses](results/loss.csv) include all four variants. [Scoring](forecast_score.py) pairs responses only after prediction. Pointwise wins compare squared errors averaged over fits, commands, resets and families. Displayed RMSE averages the roots taken separately per fit. [Action breakdown](audit.py) is an extra descriptive check.

## Shared benchmark

[Development design before integration](DESIGN.md) · [Study 01 record](https://github.com/CLMNTGQ/Physical-JEPA/commit/42fd9a2210afa16ed8e9875682e2a9c83582ae22) · [Study 02 record](https://github.com/CLMNTGQ/probe-or-step/commit/c84a85ab2effe4be432a15f3c1e5901ae7c41bec) · [References](REFERENCES.md)

Both checkouts contain byte-identical copies of `common.py`, `integrate.py`, `physical.py`, `joint.py` and six outcome banks. The simulator comes from [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/42fd9a2210afa16ed8e9875682e2a9c83582ae22/experiments/microduck/simulator.py) at SHA-256 `046f45ac001df18297c7e311eca29f90e16ab0e9b961ff3c4e151f45d6a39338`. Probe-or-Step vendors that file and the asset fetcher locally. No checkout imports the other or calls an online service to score results. The only inter-study inputs to the join are the [forecast losses](results/models.csv) from Study 01 and the [decision outcomes](results/frontier.csv) from Study 02. Each repository carries its companion's table as a checked snapshot. No forecasts enter the decision policy.

### What the files contain

- `bank/bank-*.npz` has eight families per file. Ordered IDs 256–271 fit the decision lookup and 320–351 evaluate both studies. All were previously exposed. Each family shares voltage and distance to the seam. Axes start with family, load, repeat and far tile. Two repeats independently redraw launch jitter, settling and actuator delay. A and B share the complete start within each repeat. A is index 0, including in the A/A control.
- The next axes of `xy` are command and coordinate in metres. `upright` is minimum vertical alignment, `hit` is first far-tile contact in controller ticks, 81 for no contact. `bit_input` stores 60 proprioceptive values per prefix. `fork_xy` and `fork_up` use axes prefix then suffix. Settings and replay checks are evaluator fields. Bodies, delay queues, motor state and gait state are restored at forks.
- 48 × 3 × 2 × 12 = 3,456 world starts. Eight constant commands and 16 prefix/suffix combinations share two identical branches. This gives 76,032 terminal branches before validation replays. The 288 independent full-command replays agreed at stored precision, including hit time and minimum alignment. A separate integration from Study 02 reproduced every common field of families 256 and 351. The independent sampling unit remains the family.
- [Physical checks](results/physical.csv) report raw and differenced RMS variation between resets divided by √2. For paired changes d₁, d₂, mean(d₁d₂) equals mean((d₁²+d₂²)/2) minus mean((d₁−d₂)²/2). This is a repeatability diagnostic conditional on settings. Its noise interpretation requires independent redraws with equal means. Exact replay tests numerical consistency separately.
- The oracle compares choosing one command for both possible outcomes against choosing separately, with both outcome matrices already known. It holds a start, goal and action set fixed. Distance costs in mm and binary success are separate. A different motion, reset information or a new action set can change the decision beyond this contrast.
- [Joint map](results/joint.csv) and [counts](results/joint_counts.csv) retain all 36 physical settings × four tolerances × four fees. Success requires terminal distance within the radius and alignment ≥0.5. Every comparison averages the original five goals equally. A candidate needs lower mean squared error than zero change, positive net gain, positive excess information contrast and positive advantage after cost over the best fixed command chosen on fitting data. The stronger flag additionally requires a win over ridge. Margins within 1e−10 of zero count as ties.
- Simultaneous one-sided exploratory bounds subtract the 95th percentile of the maximum centered bootstrap deviation across the relevant grid from each point estimate. The same 5,000 whole-family draws use seed 72130001. Scope is per model, action summary and contrast over 36 settings, or per decision metric over 144 settings. Fees translate the latter exactly. These intervals condition on the fitting banks and model seeds. They do not jointly cover all models and metrics or provide confirmation.

**Result.** No joint candidate in 576 cells, even at zero fee. This is a finite-grid failure. There is no identified universal threshold. Individual goal results cannot replace the equal-weight comparisons. See the [complete checksums](SHA256SUMS).
