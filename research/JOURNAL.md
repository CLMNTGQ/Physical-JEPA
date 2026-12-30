# Physical-JEPA · Experiment notes

These development experiments explain specific forecasts, limits and negative results. The linked designs and evidence retain their original scope. See [the research direction](direction-a.md) for the current scientific position.

## Load and surface seam

The ballast changes trunk mass and inertia. The far tile changes both friction and the solver time constant. Interpret them jointly. The held pair is the load and complete scene. Exclude the early collection with a duplicated reference.

[microduck-design](microduck-design.md) · [microduck-results](microduck-results.md)

## Scalar memory

The scalar embedding lost to direct regression on the reduced tasks. Preserve decision regret alongside accuracy because the mistakes can differ in cost.

[problem](problem.md)

## Path length

Training on three edges and testing longer paths did not establish general compositional transfer. Masking the final record slightly improved the seven-edge walking result.

[composition-lock](composition-lock.md)

## Material replacement

The evaluator varied material persistence while holding the recorded history fixed. The new mixture probability cannot be inferred from those unchanged records alone. Preserve the P1b stop.

[contact-protocol](contact-protocol.md)

## Command allocation

Reassigning the same command budget removed exact collisions in the informative layout. That alone did not improve the predicted signed response.

[preload-lock](preload-lock.md) · [preload-theory](preload-theory.md)

## Sensor-dependent path weights

Removing the sensor inputs to the weighting network isolated schedule information. The sensor gate beat the command gate in one of five paired fits.

[reliability-design](reliability-design.md) · [train](../experiments/microduck/train.py)

## Coverage and risk

The command-specific calibration checked paired coverage, width, contact exposure and perturbations. Predicted spread ranked actual errors poorly. Recalibration by layout limits width comparisons.

[diagnostics](../experiments/microduck/diagnostics.py)

## Privileged tile identity

With both cost matrices available, identity changed at least one best action in 20 of 128 families. Mean avoided distance was 0.029 mm. This bound excludes any cost or benefit of moving.

[value](../experiments/microduck/value.py)

## Frozen target audit

The true-future reader still trailed direct prediction. Its small gain over the JEPA reversed under launch exchange. Keep future information confined to diagnosis.

[paired-replay-design](paired-replay-design.md) · [paired-replay](paired-replay.md)

## Low-rank correction

The latent comparison passed on both blocks. The forward response failed against equal-rank variance and direct supervision. Retain the failed physical comparison.

[response](response.md) · [action-contrasts](action-contrasts.md) · [readout](readout.md)

## Threshold response by command

Frozen predictions improved on zero and the fixed teacher in all fifteen mode–speed cells. They led all alternatives in both blocks in three cells and one of five speed contrasts. The main comparison remains closed.

[use23](../use23/README.md) · [AUDIT](../use23/AUDIT.md)

## Physical memory under a bit budget

On two exposed guide panels, four bytes per object retained the JEPA endpoint error within 1.4%. Compressing the input traces instead required eight bytes to stay within the 5% tolerance across all larger budgets. The 16-bit candidate failed its comparison. A donor body reveals a mixed-panel failure even without compression. The post hoc law breakdown is descriptive.

[Protocol](../capsule/DESIGN.md) · [Results and demo](../capsule/README.md) · [Follow-up](../capsule/AUDIT.md)

## Encoding responses to future partners

At 16 bits, encoding a weighted response curve before the partner is known cuts change RMSE by 45.9% and 27.8% against the same physical operator applied after compression. The original JEPA still wins on mobile. The body proxy underestimates the mass on this unseen rig. The calibrated catalogue and non-JEPA controls preclude a general advantage claim. The first discrete implementation failed free motion and was corrected before replaying all forecasts.

[Results](../capsule/inertia/README.md) · [Derivation](../capsule/inertia/THEORY.md) · [Follow-up design](../capsule/inertia/CURVE.md)
