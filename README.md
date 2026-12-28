# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

**No JEPA advantage has been established.** A single [joint posture](research/body-sensors.md) often reveals the load. Predicting a [different movement](research/body-forecast.md) remains unreliable. Training awaits [walking validation](https://github.com/CLMNTGQ/Demiurge/blob/main/ISOLATION.md) after the [historical motor error](sweep/MOTOR-AUDIT.md).
