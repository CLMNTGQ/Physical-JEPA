# Forecast exchange between the two studies

**Proposal on hold · 21 December 2026**

[Producer responsibilities](../ADR/06-keep-prediction-and-paid-measurement-as-separate-studies.md) · [Consumer responsibilities](https://github.com/CLMNTGQ/probe-or-step/blob/main/ADR/07-separate-the-measurement-study-from-the-prediction-study.md)

The planner would need joint conditional forecasts of the reading after the first movement and outcomes under each feasible continuation. A constant-command endpoint cannot represent this branch. Before any transfer, define a versioned schema covering common units, frames, clock phase, observation cutoff, permitted action sequences, joint sample identifiers and calibration provenance. Keep evaluator-only state and labels out of both interfaces.

The consumer would need to reproduce the appropriate branch on the same clock, verify access before and after the first choice, and show that information changes a feasible decision after cost. The producer would need independent evidence of useful forecasts at the required actions and times. No model transfer, package extraction or shared runtime has been approved.

Keep [existing outcome snapshots](../ADR/07-share-mujoco-outcomes-without-a-runtime-dependency.md) separate.
