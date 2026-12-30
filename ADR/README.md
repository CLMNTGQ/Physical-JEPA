# Architecture Decision Records · Physical-JEPA

[Plan](../nextstep.md) · [Other register](../AIDR/README.md) · [Companion ADR](https://github.com/CLMNTGQ/probe-or-step/tree/main/ADR) · [Paper](../paper/main.pdf)

This register covers system boundaries, simulation, storage and reproducibility. The date is when the record was written. Linked commits establish the original sequence. Older choices are reconstructed from the cited files and grouped by decision. Accepted means that the choice was used in its stated study. It does not imply a positive result, a frozen confirmatory protocol or release approval. A proposed entry has no experimental result.

| ID | Decision | Status |
| --- | --- | --- |
| [ADR-0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [ADR-0002](0002-separate-the-simulator-from-learned-inference.md) | Separate the simulator from learned inference | Accepted |
| [ADR-0003](0003-run-the-first-mechanics-studies-on-reduced-systems.md) | Run the first mechanics studies on reduced systems | Superseded by [ADR-0005](0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md) |
| [ADR-0004](0004-represent-observations-as-a-graph-of-load-and-scene-pairs.md) | Represent observations as a graph of load and scene pairs | Accepted |
| [ADR-0005](0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md) | Use MicroDuck in MuJoCo for the active empirical suite | Accepted |
| [ADR-0006](0006-pin-policy-and-actuator-dependencies-outside-git.md) | Pin policy and actuator dependencies outside Git | Accepted |
| [ADR-0007](0007-control-payload-and-ground-response-at-a-seam.md) | Control payload and ground response at a seam | Accepted |
| [ADR-0008](0008-restore-the-full-state-before-paired-branches.md) | Restore the full state before paired branches | Accepted |
| [ADR-0009](0009-count-physical-contacts-and-preserve-full-trajectories.md) | Count physical contacts and preserve full trajectories | Accepted |
| [ADR-0010](0010-separate-explanatory-renders-from-model-inputs.md) | Separate explanatory renders from model inputs | Accepted |
| [ADR-0011](0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) | Keep a frozen scoring path beside full regeneration | Accepted |
| [ADR-0012](0012-keep-prediction-and-paid-measurement-as-separate-studies.md) | Keep prediction and paid measurement as separate studies | Accepted |
| [ADR-0013](0013-use-one-layout-for-the-two-companion-papers.md) | Use one layout for the two companion papers | Accepted |
| [ADR-0014](0014-exchange-frozen-forecasts-through-an-explicit-interface.md) | Exchange frozen forecasts through an explicit interface | Proposed |
| [ADR-0015](0015-separate-forecast-generation-from-projection-scoring.md) | Separate forecast generation from projection scoring | Accepted |
| [ADR-0016](0016-share-mujoco-outcomes-without-a-runtime-dependency.md) | Share MuJoCo outcomes without a runtime dependency | Accepted |
| [ADR-0017](0017-separate-candidate-prediction-from-response-fitting.md) | Separate candidate prediction from response fitting | Accepted for development |
| [ADR-0018](0018-isolate-source-inputs-and-audit-exposure.md) | Isolate source inputs and audit exposure before a crossing pilot | Accepted for contract tests, pilot on hold |
| [ADR-0019](0019-project-crossing-factors.md) | Project crossing factors from branch indices | Synthetic checks only |
| [ADR-0020](0020-separate-controlled-guides.md) | Separate controlled guides from robot qualification | Accepted for controlled development |
| [ADR-0021](0021-freeze-guide-forecasts.md) | Freeze predictions before matched mechanical tests | Accepted for controlled development |
| [ADR-0020](0020-separate-material-and-state-evidence.md) | Separate material response and evidence of the current state | Accepted for development |
| [ADR-0022](0022-separate-law-detection-from-response.md) | Separate law detection from estimating its effect | Accepted for controlled development |

## Add a decision

Follow [adr-tools](https://github.com/npryce/adr-tools) and the [local template](templates/template.md). Use the next available four-digit filename from the repository root. The registers have separate counters. When replacing an earlier choice, retain the original evidence, link the two statuses and update this index. For a proposal change the default status to Proposed before committing.

```bash
adr new "Describe one concrete choice"
```
