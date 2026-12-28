# 20. Separate material response from the state of a particular support

Date: 2026-12-28

## Status

Accepted for development evaluation. The [crossing contract](0019-project-crossing-factors.md) and training hold are unchanged.

## Context

Separate interactions with a body and a support can reveal the response law. A newly prepared support can still have an unknown current state. Perfect material recognition cannot distinguish two independent preparations of the same material. A simulator can inadvertently make that task easy by sharing a reset seed, hidden state or a future observation across records.

## Decision

Keep three evidence classes separate.

- For the original recombination task, evaluate the signed floor response over the declared launch distribution using only off-pair histories. Keep target-pair experience at zero.
- For any additional preparation-specific task, document which observable off-pair history constrains the target preparation, the physical continuity that carries it forward and the evolution time. Audit that link independently of family names or shared metadata. Include an independent reset and a wrong-link control. If no such link exists, bound the unresolved component. Do not score exact preparation recovery as a learning failure.
- Keep reduced-bench motion after contact with the evaluator. Pin its input checksums. No simulator package import or model input access. A reader on those trajectories diagnoses what the interaction reveals and cannot be ranked as a first forecast.

## Consequences

History may help infer the material while leaving the exact current state uncertain. Compare any model to a conditional mean and a matched mechanical filter. A known-law analysis is privileged until the law itself is fitted solely on allowed data. An improvement on a calibrated fixture cannot authorize a robot experiment.

**Evidence and related documents**

- [Design and refutation rules](../research/hidden-state-design.md)
- [Results and controls](../research/hidden-state.md)
- [Model proposal retained](../AIDR/0024-test-centred-interaction-alignment.md)
