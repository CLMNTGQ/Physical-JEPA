# 21. Test repeatable latent corrections

23 December 2026

## Status

Accepted for development

## Context

The original JEPA attenuates the action response. Linear reading from actual future sensors can recover a signal across launches.

## Decision

Correct the frozen prediction with eight directions from the cross moment of training residuals. Use an equal-rank variance control, an unfiltered fit, a floor-only fit, shifted training labels and supervised direct controls. Require independent physical evaluation.

## Consequences

The latent comparison passes on both blocks. The forward comparison fails against equal-rank variance and direct supervision. Retain the failed decision. Investigate what happens at an action switch before scaling.

[Study and boundaries](../research/response.md) · [Action effects](../research/action-contrasts.md) · [Readout](../research/readout.md)
