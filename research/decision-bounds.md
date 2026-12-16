# From representation error to the first decision

[Overview](../README.md) · [Width theorem](capacity.md) · [Paired loss](paired-objective.md) · [Review](review.md)

The [width theorem](capacity.md#3-exact-capacity-and-regret) assumes an optimal target, an exact conditional predictor and a calibrated readout. This note separates those assumptions. All expectations below concern the specified distribution. No generalization to arbitrary changes of physics is presumed.

## 1. Three decision rules with the same evidence

Let $I$ contain the three noisy source signs and the nuisance cues, with no transition on the missing physical pair. Plans have equal prior availability. The cost difference in a fixed world is $2\delta K_{11}$. With the stated prior and independent errors, conditioning gives $rH$, where $r=2\delta\rho$ and $H$ is the product of the three observations.

| Rule | Statistic used to choose | Population mean regret against the informed oracle |
| --- | --- | --- |
| Correctly specified Bayes rule | Integrate the hidden sign given the full evidence and choose by the sign of $rH$ | $\delta(1-\rho)$ |
| Direct conditional second moment | Regress $\mathbb E[Y^2\mid I,c]$ for each plan and subtract | $\delta(1-\rho)$ |
| Correctly decoded forecast containing $F=2Y^2-1$ | Half the predicted difference in $F$ | $\delta(1-\rho)$ |
| Signed-displacement mean alone | Both predictions are zero and the tie rule has no access to the histories | $\delta$ |

The direct row assumes population-optimal regression using the allowed evidence. It sees no transitions from the missing case at inference. The analytic Bayes row uses a specified model family and prior. It is an information benchmark. Equal access to test observations does not equalize prior knowledge or training cost.

**Why no predictor can beat the first row in expectation.** Given $I$, any choice, including a randomized choice, has conditional expected cost at least the smaller of the two conditional means. Subtract the same informed-oracle cost and average. This argument also holds for a learned representation of $I$ and any independent private randomness. A direct predictor given the same labels and sufficient function class can represent the deployed composite map of any latent model. Finite-sample or compute efficiency remains open.

The Bayes optimum here requires only the sign of $H$ under the assumed positive reliabilities. The reliability magnitudes affect calibration. In other families a misspecified prior can change the ranking, and a fitted Bayesian model need not attain this bound. Report misspecification separately from correctly specified performance.

## 2. A perturbation budget for approximate optimization

Work in the same finite, centered, orthonormal feature basis as the width theorem. Write $G$ for the ideal score matrix, with descending eigenvalues $w_1,\ldots,w_n$. Assume a symmetric fitted operator $\widetilde G$ in the same metric satisfies $\|\widetilde G-G\|_{\mathrm{op}}\le e$. Several perturbations with individual bounds $e_i$ can be covered by $e\le\sum_i e_i$. A fitted rank-$k$ orthogonal projector $\Pi$ has trace score within $\epsilon$ of the optimum for $\widetilde G$.

Define the ideal score deficit budget

$$
D=\epsilon+2ke.
$$

For any rank-$k$ projector $Q$, $|\mathrm{tr}(Q(\widetilde G-G))|\le ke$ by summing $k$ Rayleigh quotients. Apply this inequality at the ideal and fitted optimizers. The resulting ideal trace deficit is at most $D$. This is a deterministic implication. Empirical covariance error, estimated predictor error and distribution shift require their own bounds before applying it statistically.

**When the useful mode is selected.** Suppose $w_F>w_{k+1}$ and $k<n$. Let $g_+=w_F-w_{k+1}$. Then

$$
1-\|\Pi F\|_2^2\le D/g_+ .
$$

Indeed, write $h_i=\langle f_i,\Pi f_i\rangle$ in the ordered eigenbasis containing $F$. The top-$k$ missing weight equals the weight below the cutoff. The deficit is
$\sum_{i\le k}(1-h_i)w_i-\sum_{i>k}h_iw_i$.
Bounding the second sum with $w_{k+1}$ leaves at least $(1-h_F)g_+$. At full dimension the missing weight is identically zero.

**When the useful mode is excluded.** Suppose $w_k>w_F$. Let $g_-=w_k-w_F$ and let $\mathcal N$ be the subspace of all centered functions of the nuisance channels alone. Every basis mode outside $\mathcal N$ has eigenvalue at most $w_F$. Using $w_k$ to bound the first sum from below gives

$$
\mathrm{tr}(\Pi\Pi_{\mathcal N^\perp})\le D/g_- .
$$

Both estimates avoid division by a gap at a tie. They allow perturbations of the training operator while evaluating on the original law. A new sensor law can change the feature metric, the distribution of $H$, or its independence from nuisance variables. Those changes are not controlled by an operator error alone.

## 3. Decision error above the threshold

Let $m_c$ be the conditional mean of the selected target for plan $c$ and $\hat m_c$ its fitted forecast. Use the scaled concatenation $M=(m_a,m_b)/\sqrt{2}$ and similarly $\widehat M$. Suppose $\|\widehat M-M\|_{L^2}\le\xi$ with the usual squared Euclidean norm inside the expectation.

Project $F$ onto the selected features. The coefficient vector $v$ has norm at most one by orthonormality. Use the readout $(v,-v)/\sqrt{2}$ on the concatenated prediction. If the learned readout adds at most $\zeta$ root mean squared error to that scalar gap on $\widehat M$, the gap error relative to $rH$ is at most

$$
\eta_+=\sqrt{\min(1,D/g_+)}+\xi+\zeta .
$$

To see this, conditional expectation is a contraction in mean square. For any residual $f$ the half difference of its two conditional means has squared norm at most the average of their squared norms, hence at most $\mathbb E f^2$ under balanced plans. Apply this to $F-\Pi F$, then use the unit-norm readout and the triangle inequality. If $k=n$, replace the first term by zero.

A disagreement with the Bayes action requires a gap error of magnitude at least $r$. Each disagreement adds conditional expected regret $r$. Thus

$$
0\le \mathbb E R-\delta(1-\rho)
\le \min\{r,\eta_+,\eta_+^2/r\}.
$$

The first bound uses probability at most one, the others use the first and second moments of the error. The bound requires the stated readout calibration. An arbitrary fitted head can violate it. For a width including $F$, the exact readout and exact forecasts recover the Bayes value.

## 4. A limitation below the threshold

A small spectral error does **not** by itself imply poor decisions. Suppose a session cue $V$ is the best scalar predictive target. For $t>0$ the centered, unit-variance feature

$$
z_t=(V+tF)/\sqrt{1+t^2}
$$

has a prediction-score deficit tending to zero as $t$ tends to zero. Yet its two predicted means differ by $2trH/\sqrt{1+t^2}$. An exact real-valued sign comparison recovers the Bayes decision for every $t>0$. This counterexample rules out a blanket lower bound on regret for near-optimal codes at infinite precision.

### An explicit noisy interface

A lower bound is possible if the planner is restricted to $\widehat M+N$, where $N$ is independent isotropic Gaussian noise with variance $\sigma^2>0$ per coordinate. This is a mathematical robustness model, separate from physical sensor noise. No other input may reveal the physical sign.

Project each target onto $\mathcal N$ and denote the corresponding scaled pair of exact conditional means by $M_0$. Contraction and the exclusion bound give

$$
\|\widehat M-M_0\|_{L^2}\le\eta_-=\sqrt{D/g_-}+\xi .
$$

The variable $M_0$ is independent of $H$. For fixed means the total variation distance of the two shifted Gaussian laws is
$2\Phi(\|\widehat M-M_0\|/(2\sigma))-1$.
This follows by integrating on the half-space where one density exceeds the other and projecting onto the difference of the means. Since the standard normal density is at most $1/\sqrt{2\pi}$, this distance is at most $\|\widehat M-M_0\|/(2\sigma)$. Average conditionally over the inputs and use Cauchy–Schwarz. Any decoder of the noisy pair therefore has probability of guessing the Bayes action at most $1/2+\eta_-/(2\sigma)$, compared with one half under $M_0+N$.

Consequently

$$
\mathbb E R\ge \delta(1-\rho)+\frac{r}{2}
\max\{0,1-\eta_-/\sigma\}.
$$

Under the same noisy interface a linear readout of norm at most one in section 3 adds at most $\sigma^2$ to its mean squared gap error, by independence and zero mean. Use the same channel for both sides of any comparison. The lower bound becomes vacuous when the noise is too small relative to leakage.

## 5. What can be claimed

Equal observation access and an unrestricted predictor leave no population advantage over direct regression or the Bayes rule. The analytical advantage concerns **which target is selected within a constrained family**. A claim about neural learning would require matched capacity, training signals, observation budgets, computation, readout access and finite precision. This distinction determines the [future evaluation](evaluation.md#8-what-the-width-theorem-would-predict).
