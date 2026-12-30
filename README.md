# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

A [simple test](ambiguity23/README.md) detects an extra spring from the full reference histories. The [JEPA forecast](use23/README.md) leads all controls in both blocks on 3 of 15 combinations of mechanism and speed. **A general advantage remains unproven.**

[ADR](ADR/README.md) · [AIDR](AIDR/README.md) · [Decision history](docs/decision-history.md)
