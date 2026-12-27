# 23. Check load interactions before training

27 December 2026

## Status

Accepted for development diagnostics. Corrected pilot on hold.

## Context

The [previous comparison](../research/body.md) leaves unclear whether seeing the body helps. Perfectly reproducible historical outcomes can still depend on the friction mapping and the particular launch.

## Decision

Audit identical source libraries and separate the true future, learned target and predicted code under matched readouts. Keep the four held pairs and reset lineage explicit. Retain the signed floor effect, load interaction and ordinary trajectory checks independently.

### Frozen model and reader

Keep all five paired JEPA exports and their moving-average targets fixed. On the historical archive, fit one ridge reader per command on the opposite block of 16 families, excluding the four compared pairs. Use fitting-only scaling and penalty 0.05. Within each fit, apply the same teacher-fitted reader to actual target codes, forecast codes and forecasts with either source edge replaced by its training mean. Do not refit a decoder to compensate for a weak forecast.

The actual 160-coordinate future, its random 32-coordinate projection and the learned 32-coordinate target are evaluator diagnostics. The admissible comparison pits the prediction from source walks against zero interaction. For each of eight constant commands at 1,600 ms, measure how the signed floor effect changes between 15 g and 120 g. Require lower interaction error in both blocks and an upper paired 95% MSE difference below zero against the reference. Resample families, keeping commands, launches and tile comparisons together.

After inspecting the initial errors, exchange the two evaluation launches with all fits fixed. This post hoc diagnostic tests whether an apparent gain follows the specific launch. It changes neither training nor the primary signed-effect benchmark.

## Consequences

The [historical check](../research/interaction.md) finds a benefit from the raw future only when read on the corresponding launch. The target reader loses to its equal-width random control. The predicted interaction is attenuated and loses to zero. Preserve all five frozen exports. Hold new training and policy transfer. The [pilot contract](../sweep/pilot_contract.py) can screen a qualified manifest and matched trajectories when available. It cannot certify simulation accuracy.

The forecast increases interaction MSE over zero by 0.456 mm², with a family-resampled 95% interval of [0.126, 0.909]. This rejects the gain for the tested forecast. The teacher comparison concerns this representation **with this reader**. Other decoders remain untested. The historical weights predate the new exposure contract. A new target or predictor would require separate evidence on qualified crossings.

**Evidence and related documents**

- [ADR-0018](../ADR/0018-isolate-source-inputs-and-audit-exposure.md) · [Design and post hoc extension](../research/interaction-design.md) · [Evaluator](../sweep/interaction.py)
- [Paired errors](../sweep/interaction/contrasts.csv) · [Launch exchange](../sweep/interaction/launch_check.csv) · [Previous switch decision](0022-test-observations-after-a-switch.md)
