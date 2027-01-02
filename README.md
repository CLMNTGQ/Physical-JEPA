# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Capsule-JEPA

**[What should a three-bit capsule compute? (PDF)](capsule/architecture/composition/Capsule-JEPA-Composition.pdf)** · [Code and replay](capsule/architecture/composition/README.md) · [Architecture](capsule/architecture/README.md)

Write each object once. Can two short messages predict how a new load and surface interact under a command chosen later? In a finite example, three computed bits preserve interactions that every deletion of a raw reading loses. A reader can turn those bits into seven features when needed. A simple rule solves the prediction test. The [earlier timing study](capsule/architecture/selection_law/README.md) asks when the writer knows which properties matter. The proposed 16-bit sensor writers remain untrained.

[Can four bytes preserve a physical prediction?](capsule/README.md) On controlled guides, the compressed model stayed within 1.4% of its original endpoint error. The [16-bit response curve](capsule/inertia/README.md) helps on a single-mass guide and fails to beat the original model on a coupled guide. [Run the example](capsule/README.md#open-a-capsule).

## Current status

A [simple test](ambiguity23/README.md) detects an extra spring from the full reference histories. The [JEPA forecast](use23/README.md) leads all controls in both blocks on 3 of 15 combinations of mechanism and speed. **A general advantage remains unproven.**

[ADR](ADR/README.md) · [AIDR](AIDR/README.md)
