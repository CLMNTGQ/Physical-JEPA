# AIDR-0003 · Separate the predictor’s contribution from the reader’s

Attribution rule · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

A decoder can compensate for a weak forecast or fail because a new predictor changes its input distribution. A command-specific reader can also inject action information.

## Decision

Compare the original and updated predictors under a common frozen reader. Report a matched refit separately. When projection is involved, pass both true futures and a training-only linear baseline through the same basis. With command-specific readers, change the predictor’s command while holding the reader fixed.

## Consequences and review

Keep true-future diagnostics outside deployed rankings. Credit the predictor only for gains that survive these controls in physical units. Reassess whenever the target space, reader or command routing changes.

## Evidence

[Projection audit](../research/projection-audit.md) · [Command routing](../research/command-routing.md) · [Reader transfer](../experiments/microduck/transfer.py)

Original records · [AIDR-0003](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0003-disentangle-predictor-accuracy-from-decoder-compatibility.md) · [AIDR-0017](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0017-locate-attenuation-before-changing-the-predictor.md) · [AIDR-0018](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0018-keep-projected-ridge-as-a-control-for-the-target.md) · [AIDR-0026](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0026-isolate-physical-action-response.md)
