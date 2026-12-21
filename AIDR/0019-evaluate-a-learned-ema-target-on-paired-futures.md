# 19. Evaluate a learned EMA target on paired futures

Date: 2026-12-21

## Status

Accepted

## Context

The historical sensor gate has a fixed PCA target. It missed both original energy criteria. The projection audit separated attenuation of the true paired response from the error of predicting it. A trained JEPA needs a learned target and a separate test of physical fidelity.

## Decision

Use an action-conditioned sensor encoder and predictor with a stopped target updated by a 0.99 EMA. Compare the paired latent term to its removal, a frozen random target and direct XY. Read out terminal position from training codes after freezing. Keep zero change, ridge and the historical model. Generate forecasts separately per world and couple only the training loss and the evaluator. The fixed-horizon sweep is separate from the prospective recurrent protocol.

## Consequences

The full-menu paired JEPA has 4.150 mm effect error against 4.133 mm for zero change. No point win over zero survives the simultaneous comparison. Keep the five exported fits, failed historical margin and negative benchmark. An advantage on a selected action cannot support forecast transfer.

**Evidence and related documents**

- [Design recorded before integration](../sweep/DESIGN.md)
- [Architecture and scope](../research/jepa-architecture.md)
- [Scores](../sweep/results/summary.csv) and [weights](../sweep/weights)
