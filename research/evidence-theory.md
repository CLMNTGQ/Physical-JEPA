# Can agreement hide a common error?

[Scalar pilot](evidence-pilot.md) · [Calculation](../experiments/evidence/disagreement.py) · [Simulation](../results/evidence/disagreement.csv)

Supplementary analysis after the [confirmation protocol](evidence-lock.md) was fixed. No change to benchmark decisions.

## A difference can predict squared error without predicting its sign

Let $C$ be a Bernoulli variable of mean $\pi$, independent of the centered Gaussian variables from the pilot. Use $X_i=Q+C U_i+N_i$, $Y=Q+T$, with pair error variance $s^2$, correlation $\rho$ and independent sensor noise variance $n^2$. The variance of the separate target perturbation is $t^2$ and is held fixed here. Let $D=X_1-X_2$ and $E=Y-(X_1+X_2)/2$. The latter is the error of a simple average.

**Proposition.** The covariance between squared disagreement and squared error is

$$
\operatorname{Cov}(D^2,E^2)=\pi(1-\pi)(1-\rho^2)s^4.
$$

**Proof.** Given $C=c$, the Gaussian sum and difference of the two errors have zero covariance. Consequently $D$ and $E$ are independent conditional on $C$, and

$$
\begin{aligned}
\mathbb E[D^2\mid c] &=2n^2+2c(1-\rho)s^2,\\
\mathbb E[E^2\mid c] &=t^2+n^2/2+c(1+\rho)s^2/2.
\end{aligned}
$$

The covariance of these conditional means is the product of their two slopes times the variance of $C$. The within-regime covariance vanishes. If instead the independent target error has variance $t_c^2$ in regime $c$, add $2\pi(1-\pi)(1-\rho)s^2(t_1^2-t_0^2)$ to the right side.

**Implication.** For nonzero variance of $D^2$, the best affine predictor of $E^2$ using $D^2$ improves on the best constant in mean square by $\operatorname{Cov}(D^2,E^2)^2/\operatorname{Var}(D^2)$. At perfect overlap, $D=N_1-N_2$ is independent of both $C$ and $E$. Even nonlinear processing of that difference cannot improve the prediction of squared error. The raw histories and their average may still be informative.

**Check.** With $\pi=1/2$, $s=.5$, $n=.4$, $t=.2$ and 400,000 draws for each overlap, the theoretical covariances for $\rho=0,1/3,1$ are 0.015625, 0.013889 and 0. Estimates are 0.015724, 0.014042 and −0.000136. The calculation does not identify a learned latent, model the nonlinear simulator exactly, or show that the best affine gain is monotone in overlap.

## Prior work and scope

[Robust group synchronization](https://arxiv.org/abs/1912.11347) already uses cycle consistency to estimate corruption. [Variational JEPA](https://arxiv.org/abs/2601.14354) models distributions in latent space. [OneWorld](https://arxiv.org/abs/2609.30946) connects multiple actions through a common mechanism. [SWAP](https://arxiv.org/abs/2612.11970) assesses how strongly observed contact should affect another forecast. [LeMémoire](https://arxiv.org/abs/2611.38780) conditions a world model on transitions in its current world. The narrower question here is whether disagreement among paths on **other pairs** can inform the distribution of action effects at a pair with no local experience. No priority claim is made for the Gaussian calculation, cycle consistency, shared sampling or stochastic JEPA.
