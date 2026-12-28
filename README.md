# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

**The JEPA has yet to outperform simpler methods.** In the [historical study](research/centred.md), its command-specific error was 3.62 mm against 3.57 mm for zero. A [body reference](research/body-reference.md) improves prediction on two reduced fixtures. Robot training awaits [simulator validation](https://github.com/CLMNTGQ/Demiurge/blob/main/nextstep.md) after a [motor mapping error](sweep/MOTOR-AUDIT.md).
