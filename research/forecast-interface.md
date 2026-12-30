# Forecast exchange between the two studies

**Proposal on hold · 21 December 2026 · Reviewed 30 December 2026**

[Producer responsibilities](../ADR/0012-keep-prediction-and-paid-measurement-as-separate-studies.md) · [Consumer responsibilities](https://github.com/CLMNTGQ/probe-or-step/blob/main/ADR/0011-separate-the-measurement-study-from-the-prediction-study.md)

The planner would need joint conditional forecasts of the reading after the first movement and outcomes under each feasible continuation. A constant-command endpoint cannot represent this branch. Before any transfer, define a versioned schema covering common units, frames, clock phase, observation cutoff, permitted action sequences, joint sample identifiers and calibration provenance. Keep evaluator-only state and labels out of both interfaces.

The consumer would need to reproduce the appropriate branch on the same clock, verify access before and after the first choice, and show that information changes a feasible decision after cost. The producer would need independent evidence of useful forecasts at the required actions and times. No model transfer, package extraction or shared runtime has been approved.

Keep [existing outcome snapshots](../ADR/0016-share-mujoco-outcomes-without-a-runtime-dependency.md) separate. See the [original producer proposal](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0014-exchange-frozen-forecasts-through-an-explicit-interface.md) and [consumer proposal](https://github.com/CLMNTGQ/probe-or-step/blob/07e424f136c0280404a8012cb564728bc7473f19/ADR/0013-exchange-frozen-forecasts-through-an-explicit-interface.md).
