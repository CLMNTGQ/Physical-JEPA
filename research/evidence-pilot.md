# Repeated measurements or independent physical interactions?

[Design](transferability-plan.md) · [Simulator](../experiments/evidence/benchmark.py) · [Checks](../experiments/evidence/pilot.py) · 17 December 2026

**Pilot decision.** Proceed to a learned comparison. Which records are repeated matters for predicting action differences when a given body and surface interact in a persistent way. A physical estimator can exploit this already. No neural advantage follows from this pilot.

## P0. Conditional risk

Use the [Gaussian model and notation](transferability-plan.md#2-establish-what-can-be-learned-before-training). The average of the two observations is $Q$ plus noise of variance $c_\rho=((1+\rho)s^2+n^2)/2$. The difference has zero covariance with both this average and the target. Joint Gaussianity makes the difference uninformative conditional on the average. One scalar regression gives the posterior mean $v(X_1+X_2)/(2(v+c_\rho))$ and squared error risk $R_\rho=t^2+vc_\rho/(v+c_\rho)$. Thus

$$
R_1-R_0=\frac{v^2 s^2}{2(v+c_1)(v+c_0)}.
$$

Repeated and distinct routes are equivalent for $s=0$. For $v>0$ the difference is positive whenever persistent route errors have positive variance. A target-only component increases both risks equally. Copying one measurement instead of remeasuring replaces $c_\rho$ with $s^2+n^2$. The derivation allows singular duplicates by conditioning on just one observation.

A full covariance calculation and [300,000 simulated draws per cell](../results/evidence/scalar.csv) agree with the formula. At $v=1,s=.5,n=.4,t=.2$ the risks for repeated and distinct routes are 0.28812 and 0.21012. Simulated values are 0.28796 and 0.21024. This identity is a check under stated assumptions. The nonlinear simulators have neither Gaussian observations nor constant sensitivity along a path.

## P1. Matched nonlinear worlds

Use three recorded pairs twice or two different paths of three, with the same target, first route, goals and sensor error draws. The known graph supplies path order. Discard local names and exchange the two paths at random. All target transitions are excluded. The effect for each pair is a fresh standardized uniform deviate multiplied by 0, 0.5 or 1 times a domain scale. It persists across measurements. Fresh white Gaussian sensor noise has standard deviation 0 or 3.5% of the root mean channel variance in a disjoint reference set. The spring adds 0.125 log units at unit standard deviation to the stiffness-to-mass log ratio. The platform applies a left rotation of 0.17 radians at unit standard deviation. No clipping is applied to these physical draws.

A law-aware estimator inverts the two support trajectories, recombines each path, averages the two estimates in response coordinates and simulates all eight actions. Spring inversion uses a grid and a local linear correction bounded to ratios 12–320 and damping factors 0.55–1.55. Platform inversion uses the direction and norm of the eight-step path. A common two-feature encoder and linear reconstruction from all eight embeddings are fitted once on 2,048 separate families per domain. For each family, average the squared errors on the seven two-dimensional differences from action one. The reported intervals are descriptive normal intervals on paired family differences, without multiplicity adjustment.

| Domain | Effect | Repeat MSE | Distinct MSE | Repeat minus distinct, 95% interval |
| --- | --- | ---: | ---: | ---: |
| Spring | Full | 0.41481 | 0.26678 | 0.14803 [0.11752, 0.17855] |
| Platform | Full | 0.60023 | 0.36069 | 0.23954 [0.19653, 0.28255] |

All rows use sensor noise and 1,024 families per domain. With zero pair effect the intervals contain zero for both domains. With full effects and noise the first-plan excess cost also falls by 0.002088 on the spring and 0.000476 on the platform. Units differ across domains. Simple shrinkage by 15% toward the training mean already lowers the full-effect repeated-route losses to 0.34999 and 0.52486. This is evidence of room to improve on direct inversion. The achievable optimum given the sensor traces is unknown.

[All settings and copies](../results/evidence/pilot.csv) · [Paired differences](../results/evidence/pilot_pairs.csv) · [Hidden twins and integration checks](../results/evidence/twins.csv)

## An unobservable interaction

Keep histories fixed and change only the query perturbation between equally likely signs at one domain scale. Write $D_+$ and $D_-$ for the two true vectors of action contrasts. Even with both alternatives supplied, the minimum expected squared error per coordinate is $\|D_+-D_-\|^2/(4\cdot14)$. The minimum regret is the minimum of the averaged cost vectors minus the average of their minima. At full amplitude, the best action changes for 20.12% of spring families and 36.91% of platform families. The mean regret floors are 0.001426 and 0.0001764. The learner cannot know the sign. Measuring uncertainty is necessary.

The next comparison must test forecasts on previously unseen overlap, with an explicit alternative that uses the same evidence and a known physical law. It must keep action costs separate from representation scores. Neither this pilot nor the scalar identity demonstrates that a JEPA learns the appropriate uncertainty.
