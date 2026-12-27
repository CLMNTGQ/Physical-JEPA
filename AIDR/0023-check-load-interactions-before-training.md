# 23. Check load interactions before training

27 December 2026

## Status

Accepted for development diagnostics. Corrected pilot on hold.

## Context

The [previous comparison](../research/body.md) leaves unclear whether seeing the body helps. Perfectly reproducible historical outcomes can still depend on the friction mapping and the particular launch.

## Decision

Audit identical source libraries and separate the true future, learned target and predicted code under matched readouts. Keep the four held pairs and reset lineage explicit. Retain the signed floor effect, load interaction and ordinary trajectory checks independently.

## Consequences

The [historical check](../research/interaction.md) finds a benefit from the raw future only when read on the corresponding launch. The target reader loses to its equal-width random control. The predicted interaction is attenuated and loses to zero. Preserve all five frozen exports. Hold new training and policy transfer. The [pilot contract](../sweep/pilot_contract.py) can screen a qualified manifest and matched trajectories when available. It cannot certify simulation accuracy.
