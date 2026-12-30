# Physical-JEPA · Experiment notes

These development experiments explain specific forecasts, limits and negative results. The linked designs and evidence retain their original scope. See [the research direction](direction-a.md) for the current scientific position.

The dates below identify the source records. Moving these notes on 30 December 2026 did not create new experiments.

## Load and surface seam

The ballast changes trunk mass and inertia. The far tile changes both friction and the solver time constant. Interpret them jointly. The held pair is the load and complete scene. Exclude the early collection with a duplicated reference.

[microduck-design](microduck-design.md) · [microduck-results](microduck-results.md) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0007-control-payload-and-ground-response-at-a-seam.md)

## Scalar memory

The scalar embedding lost to direct regression on the reduced tasks. Preserve decision regret alongside accuracy because the mistakes can differ in cost.

[problem](problem.md) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0002-test-scalar-memory-against-direct-decision-learning.md)

## Path length

Training on three edges and testing longer paths did not establish general compositional transfer. Masking the final record slightly improved the seven-edge walking result.

[composition-lock](composition-lock.md) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0004-test-compositional-memory-beyond-training-path-length.md)

## Material replacement

The evaluator varied material persistence while holding the recorded history fixed. The new mixture probability cannot be inferred from those unchanged records alone. Preserve the P1b stop.

[contact-protocol](contact-protocol.md) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0007-break-the-association-between-past-and-future-materials.md)

## Command allocation

Reassigning the same command budget removed exact collisions in the informative layout. That alone did not improve the predicted signed response.

[preload-lock](preload-lock.md) · [preload-theory](preload-theory.md) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0008-reallocate-commands-at-a-fixed-evidence-budget.md)

## Sensor-dependent path weights

Removing the sensor inputs to the weighting network isolated schedule information. The sensor gate beat the command gate in one of five paired fits.

[reliability-design](reliability-design.md) · [train](../experiments/microduck/train.py) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0009-isolate-the-contribution-of-sensor-dependent-path-weights.md)

## Coverage and risk

The command-specific calibration checked paired coverage, width, contact exposure and perturbations. Predicted spread ranked actual errors poorly. Recalibration by layout limits width comparisons.

[diagnostics](../experiments/microduck/diagnostics.py) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0014-calibrate-forward-intervals-and-audit-risk-separately.md)

## Privileged tile identity

With both cost matrices available, identity changed at least one best action in 20 of 128 families. Mean avoided distance was 0.029 mm. This bound excludes any cost or benefit of moving.

[value](../experiments/microduck/value.py) · [Source note, 21 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0016-bound-the-value-of-revealing-only-the-tile.md)

## Frozen target audit

The true-future reader still trailed direct prediction. Its small gain over the JEPA reversed under launch exchange. Keep future information confined to diagnosis.

[paired-replay-design](paired-replay-design.md) · [paired-replay](paired-replay.md) · [Source note, 22 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0020-audit-the-frozen-sensor-target.md)

## Low-rank correction

The latent comparison passed on both blocks. The forward response failed against equal-rank variance and direct supervision. Retain the failed physical comparison.

[response](response.md) · [action-contrasts](action-contrasts.md) · [readout](readout.md) · [Source note, 23 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0021-test-repeatable-latent-corrections.md)

## Threshold response by command

Frozen predictions improved on zero and the fixed teacher in all fifteen mode–speed cells. They led all alternatives in both blocks in three cells and one of five speed contrasts. The main comparison remains closed.

[use23](../use23/README.md) · [AUDIT](../use23/AUDIT.md) · [Source note, 30 December](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0029-score-threshold-response-by-command.md)
