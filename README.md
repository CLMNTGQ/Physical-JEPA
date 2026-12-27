# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can a World Model Predict the Effect of a Floor Change? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

**Direct regression was more accurate.** In the [original benchmark](research/response.md), the corrected JEPA predicted the change in distance with a root mean square error of 4.00 mm, compared with 3.51 mm for direct regression.

A [motor friction error](sweep/MOTOR-AUDIT.md) limits these findings. Training is paused pending validation of [Démiurge](https://github.com/CLMNTGQ/Demiurge).
