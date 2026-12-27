# 18. Isolate source inputs and audit exposure before a crossing pilot

Date: 2026-12-27

## Status

Accepted for development contract tests. The corrected pilot remains on hold.

## Context

[ADR-0017](0017-separate-candidate-prediction-from-response-fitting.md) separates forecasting and fitting. A single held pair still permits the other three cells of a load–floor comparison to leak through preprocessing, reader fitting or calibration. Two identifiers can also share the same reset. Reading a filtered view of a complete simulator archive inside the forecaster would give it unnecessary access.

## Decision

Keep three functions separate in the [pilot contract](../sweep/pilot_contract.py).

| Boundary | Input and responsibility | Rejection or output |
| --- | --- | --- |
| Exposure audit | Inspect declared normalization, fitting, readout, tuning, calibration and evaluation records. Hold out both loads crossed with both floors from every preparation stage. | Reject families shared across phases, reset lineages shared across phases or families, and incomplete target coverage. Require two matched target launches per evaluation family, each covering all four pairs. |
| Source assembly | For one candidate, use three reference paths. Each path combines the queried body on a reference floor, a reference body on that floor and the reference body on the queried floor. Request commands 5 and 2 on each edge. | Materialize 18 finite floating-point traces, each with 120 samples of 20 channels at 20 ms intervals ending at 2,400 ms. Reject an invalid clock, a held reference factor or a missing trace. |
| Evaluation | Keep paired outcomes, reset and material identifiers, the simulation acceptance flag and comparisons across integration steps with the evaluator. | A failed upstream check stops the screen. A positive repeatability margin permits a source audit only. |

The forecast interface receives the assembled array for one candidate and a public command or sequence. It receives zero observations from the target pair, including the packet available to the separate decision study. Paired effects are formed after independent forecasts.

## Consequences

The [synthetic tests](../sweep/test_pilot_contract.py) check declared access, input construction and numerical stopping conditions. The checker trusts the supplied canonical identities, completeness of the access log and upstream result. It cannot detect a hidden alias, an omitted read or a false acceptance flag on its own. Before using a real pack, reconcile those fields with the versioned simulator manifest and independently check the family and reset mapping. The archived 5 Hz bank cannot qualify a 50 Hz crossing.

**Evidence and related documents**

- [Implementation revision](https://github.com/CLMNTGQ/Physical-JEPA/commit/092e379a30c8ff3b623c8a80f18ef7623f4665f6) · [Design](../research/interaction-design.md)
- [AIDR-0023](../AIDR/0023-check-load-interactions-before-training.md) · [Simulator data boundary](https://github.com/CLMNTGQ/Demiurge/blob/main/ADR/0001-simulator-boundary.md)
