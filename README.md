# Physical-JEPA

Physical-JEPA is a world model for MicroDuck, a biped simulated in MuJoCo. It encodes joint angles and inertial measurements to predict the effects of eight walking commands.

**Study 01** · [Can World Models Recombine Physical Experience? (PDF)](paper/main.pdf)

## Research question

MicroDuck has walked on soft ground without a load and carried a load on rigid ground. Can it predict how switching to soft ground will change its travel distance under load?

## Current status

A [controlled study](research/fixture-learning.md) found lower error at 200 ms for one JEPA variant on a two-mass system. A kernel predictor won on one-mass recombination and the full nominal coupled trajectory. **A general JEPA advantage remains unproven.**
