# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

In a [controlled replication](research/mode-transfer.md), a kernel predictor won on one-mass systems and a direct predictor won on the nominal two-mass system at 200 ms. **No JEPA advantage over the strongest simple controls has been established.**
