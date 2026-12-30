# 22. Separate detection of a physical law from estimation of its effect

30 December 2026 · Accepted for controlled development

## Context

An on/off comparison at fixed parameters can greatly overstate the information available when mass, stiffness and relaxation are unknown. Evaluating a model on both supports together would also give it more information than the original independent forecasts received.

## Decision

Use an offline evaluator with three disjoint stages. First construct source means for reference partners and find opposite-law neighbors by source distance alone. Then compute signed answers for selected parameters. Finally compare the result with frozen forecasts on their original full histories. Keep actual noise draws for a separate, single-call test of linearity. Use the same exposure blocks, seed order, physical units, sampling phase and support ordering as the [controlled replication](0021-freeze-guide-forecasts.md).

Count the body once in joint comparisons. Retain the single-call body-plus-one-support distances. Evaluator-only data include true parameters, alternate laws, both supports together, and query outcomes. A forecast receives none of those. Pin inputs and outputs with hashes. Keep search-clock sensitivity distinct from solving a fixed pair more accurately.

## Consequences

The [two-world calculation](../ambiguity23/README.md) can exhibit a limit on prediction for a particular short history. Its prior and time window differ from the learned experiment. It cannot provide a general error floor for that experiment. The [command audit](../use23/README.md) addresses the separate question of whether an observed change drives an accurate forecast. Neither calculation authorizes coupled decision experiments, robot transfer or optimization on exposed settings.
