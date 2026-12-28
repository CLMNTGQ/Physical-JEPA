# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

**The JEPA has yet to outperform simpler methods.** In the [original benchmark](research/response.md), direct regression predicted the floor effect more accurately. For the [command-specific effect of load and floor](research/centred.md), the JEPA obtained 3.62 mm RMSE against 3.57 mm for zero.

A [motor friction error](sweep/MOTOR-AUDIT.md) limits these historical results. Training is paused while [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/CONTACT.md) undergoes validation.
