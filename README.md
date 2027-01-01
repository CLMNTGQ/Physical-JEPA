# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Capsule-JEPA

**[Architecture note (PDF)](capsule/architecture/Capsule-JEPA.pdf)** · [Prototype and proofs](capsule/architecture/README.md)

Write each object once. Can two short messages predict what happens when a new load meets a new surface under a command chosen later? [Start on page 44](capsule/architecture/Capsule-JEPA.pdf#page=44). In a [three-bit test](capsule/architecture/reliability/README.md), changing which codes new objects receive protects a rare interaction. A shared disturbance fools the selector. The proposed 16-bit sensor writers remain untrained.

[Can four bytes preserve a physical prediction?](capsule/README.md) On controlled guides, the compressed model stayed within 1.4% of its original endpoint error. The [16-bit response curve](capsule/inertia/README.md) helps on a single-mass guide and fails to beat the original model on a coupled guide. [Run the example](capsule/README.md#open-a-capsule).

## Current status

A [simple test](ambiguity23/README.md) detects an extra spring from the full reference histories. The [JEPA forecast](use23/README.md) leads all controls in both blocks on 3 of 15 combinations of mechanism and speed. **A general advantage remains unproven.**

[ADR](ADR/README.md) · [AIDR](AIDR/README.md)
