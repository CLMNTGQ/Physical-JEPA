# 20. Separate controlled guide experiments from robot qualification

29 December 2026 · Accepted for controlled development

## Context

The [walking study](../nextstep.md) still lacks convergence in its independent trajectory screen. Its existing archive also has a known friction indexing problem. We need an independent environment in which a claimed learning mechanism can fail for reasons other than walking instability.

## Decision

Implement a vectorized, deterministic guide inside the study. Cross-check it offline against the [independent MuJoCo fixture](https://github.com/CLMNTGQ/Demiurge/blob/main/fixtures/README.md) using two pinned CSV hashes. Expose noisy displacement histories through fixed roles and keep family identity, law, physical parameters and evaluation outcomes out of the neural interface. Forecast A and B independently, before scoring their difference. Preserve separate checksums, scripts and development seeds.

## Consequences

The [guide experiment](../fixtures/README.md) can run without robot assets. The two simulators agree on the specified grid. This establishes no equivalence to frictional, closed-loop walking. No guide data may enter the walking fit, release or confirmation sets.
