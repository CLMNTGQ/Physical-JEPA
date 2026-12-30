# AIDR-10 · Seal each capsule before its partner and command are known

Capsule-JEPA · Per-object memory and evidence · 30 December 2026

## Context

The [earlier pilot](../capsule/README.md) preserved both useful forecasts and an error in the original model. A writer that already knows its partner could transmit one predicted answer and pass an endpoint test without learning a reusable physical memory.

## Decision

For a Capsule-JEPA claim, encode each component separately from its permitted reference observations. Commit to a finite packet before the new partner and command are supplied. Reuse those identical bytes for substitutions and commands. At inference allow only the packets, the command and frozen shared components. Count packet bits, model weights, any shared calibration and compute separately.

Report the signed support effect and its change under body replacement. Distinguish the fidelity of a packet to a fitted model from accuracy against independent physical outcomes. A specific claim about identifying interactions independently of arbitrary object effects requires a fixed-feature coverage and noise analysis. An assumption that restricts those effects must be stated.

## Consequences and review

The number of bits, expansion, projection, acquisition design and loss are research variables. The [learned teacher](07-evaluate-a-learned-ema-target-on-paired-futures.md) and [comparison rules](09-compare-signed-and-frozen-targets.md) still apply. Partner-conditioned memory or a later sensor update changes the question and needs its own evaluation. Revisit the packet boundary only for a separately defined task that supplies such information.

## Evidence

[Architecture and proofs](../capsule/architecture/Capsule-JEPA.pdf) · [Code and limits](../capsule/architecture/README.md) · [Response-curve failure on a coupled system](../capsule/inertia/README.md) · [Observability](03-bound-what-identical-histories-can-reveal.md)
