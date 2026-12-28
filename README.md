# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

**No JEPA advantage has been established.** On the [historical data](sweep/MOTOR-AUDIT.md), the [frozen JEPA](research/command-routing.md) has 4.150 mm of error on the signed floor effect, versus 3.744 mm for direct prediction. [Rescaling](research/amplitude.md) cannot close this gap. New training awaits [walking validation](https://github.com/CLMNTGQ/Demiurge/blob/main/LOCAL14.md).
