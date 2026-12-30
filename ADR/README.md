# Physical-JEPA · Architecture decisions

These choices define component boundaries, data contracts, reproducibility and qualification. The register keeps decisions that still govern work, including binding stops.

[AI decisions](../AIDR/README.md) · [Decision history](../docs/decision-history.md) · [Experiment notes](../research/JOURNAL.md) · [Recording rules](../CONTRIBUTING.md) · [Plan](../nextstep.md)

| ID | Decision | Scope |
| --- | --- | --- |
| [ADR-0002](0002-separate-the-simulator-from-learned-inference.md) | Separate inference from simulation and paired evaluation | Study contract |
| [ADR-0004](0004-represent-observations-as-a-graph-of-load-and-scene-pairs.md) | Represent experience as a graph of observed pairs | Representation contract |
| [ADR-0005](0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md) | Use a pinned MicroDuck stack for robot experiments | Robot reference · release on hold |
| [ADR-0008](0008-restore-the-full-state-before-paired-branches.md) | Restore complete state before counterfactual branches | Robot reference |
| [ADR-0011](0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) | Support frozen scoring and complete regeneration | Reproducibility |
| [ADR-0012](0012-keep-prediction-and-paid-measurement-as-separate-studies.md) | Separate first forecasts from paid observations | Study boundary |
| [ADR-0016](0016-share-mujoco-outcomes-without-a-runtime-dependency.md) | Share immutable MuJoCo results without a runtime dependency | Joint data contract |
| [ADR-0018](0018-isolate-source-inputs-and-audit-exposure.md) | Enforce holdouts across every preparation stage | Development contract · synthetic checks only |
| [ADR-0023](0023-separate-controlled-guides.md) | Evaluate controlled guides independently of the robot | Controlled development |

The guide contract now uses ADR-0023. See the [two original 0020 entries](../docs/decision-history.md#adr-history) for the numbering correction.

Use the [template](templates/template.md) only for a new decision. Reserve all IDs through ADR-0023, including gaps. Check history before allocating the next ID.
