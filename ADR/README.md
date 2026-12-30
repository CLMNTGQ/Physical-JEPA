# Physical-JEPA · Architecture decisions

These choices define component boundaries, data contracts, reproducibility and qualification. The register keeps decisions that still govern work, including binding stops.

[AI decisions](../AIDR/README.md) · [Experiment notes](../research/JOURNAL.md) · [Recording rules](../CONTRIBUTING.md) · [Plan](../nextstep.md)

| ID | Decision | Scope |
| --- | --- | --- |
| [ADR-01](01-separate-the-simulator-from-learned-inference.md) | Separate inference from simulation and paired evaluation | Study contract |
| [ADR-02](02-represent-observations-as-a-graph-of-load-and-scene-pairs.md) | Represent experience as a graph of observed pairs | Representation contract |
| [ADR-03](03-use-microduck-in-mujoco-for-the-active-empirical-suite.md) | Use a pinned MicroDuck stack for robot experiments | Robot reference · release on hold |
| [ADR-04](04-restore-the-full-state-before-paired-branches.md) | Restore complete state before counterfactual branches | Robot reference |
| [ADR-05](05-keep-a-frozen-scoring-path-beside-full-regeneration.md) | Support frozen scoring and complete regeneration | Reproducibility |
| [ADR-06](06-keep-prediction-and-paid-measurement-as-separate-studies.md) | Separate first forecasts from paid observations | Study boundary |
| [ADR-07](07-share-mujoco-outcomes-without-a-runtime-dependency.md) | Share immutable MuJoCo results without a runtime dependency | Joint data contract |
| [ADR-08](08-isolate-source-inputs-and-audit-exposure.md) | Enforce holdouts across every preparation stage | Development contract · synthetic checks only |
| [ADR-09](09-separate-controlled-guides.md) | Evaluate controlled guides independently of the robot | Controlled development |

Use the [template](templates/template.md) for a new decision. Start at `ADR-01` and number entries consecutively within this register.
