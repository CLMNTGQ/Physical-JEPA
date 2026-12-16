# How wide must a predictive representation be?

[Overview](../README.md) · [Scalar precursor](reference-information.md) · [Loss](paired-objective.md) · [Decision bounds](decision-bounds.md) · [Literature](related-work.md#tools-for-the-width-analysis)

**Status.** This is a population calculation for an explicit family of distributions. Width counts orthonormal future features presented through their conditional means. It does not measure storage bits, the dimension of a hidden robot state or the number of neural network parameters.

**Main result.** For any of five specified scores, the smallest width guaranteeing a useful physical feature at every optimum is one plus the number of nuisance products that score at least as highly. Counting individual nuisance channels can underestimate this width. A simple direct predictor attains the best possible decision in the same family.

## 1. Information and predictions

The three source edges are $10,01,00$ and the missing pair is $11$. As in the [scalar model](reference-information.md#3-a-noisy-physical-combination-with-no-one-edge-shortcut), independent fair body and environment signs give $K_{ij}=B_i E_j$. Each observed sign $L_e$ is its edge sign times a sign error of mean $\rho_e>0$. The errors are mutually independent and independent of the body and environment signs. Write

$$
H=L_{10}L_{01}L_{00},\qquad \rho=\prod_e\rho_e,\qquad
\mathbb E[K_{11}\mid I]=\rho H.
$$

The plans $a,b$ have signs $s_a=1,s_b=-1$ and are assigned uniformly and independently of the entire world during fitting. Conditional on $K_{11},c$, a motion $Y$ is nonzero with probability $1/2+s_c\delta K_{11}$, where $0<\delta<1/2$. When nonzero it takes values $-1$ and $+1$ with equal probability, independently of everything else given the nonzero event. The physical cost is $Y^2$. The centered useful target and its predictability are

$$
F=2Y^2-1,\qquad r=2\delta\rho,\qquad
\mathbb E[F\mid I,c]=s_c r H.
$$

Add $p$ command indicators $U_i$ and $q$ session indicators $V_j$, all signs. Their conditional means are $s_c\lambda_i T_i$ and $\kappa_j S_j$, with $0<\lambda_i,\kappa_j<1$. The record $I$ contains the source signs, all always-visible fair cues $T_i$, and independent fair markers $S_{je}$ stored on edges $e$ in a nonempty set $B_j^{\mathrm{cue}}$. Define $S_j$ as the product of those markers. All cues are mutually independent and independent of the physical process, even on a shared edge. Given $I,c$ the future channels are independent with the stated laws.

Hiding edge $e$ removes $L_e$ and every marker on that edge. Thus $H$ averages to zero and so does each product containing a missing independent marker. This law is explicit to make the sources of a failure observable. It is not a contact model for MicroDuck.

## 2. A score for each possible feature

The future observation is $O=(Y,U_1,\ldots,U_p,V_1,\ldots,V_q)$. A target $z(O)\in\mathbb R^k$ has zero mean and identity covariance under the pooled law. Let $m_c=\mathbb E[z\mid I,c]$, $d=(m_a-m_b)/2$, and $I^{-e}$ denote the record without edge $e$. Fix a distribution $\pi$ over deletions independently of the observations. A point mass at $00$ recovers the original reference criterion.

$$
\begin{aligned}
P &= \mathbb E\|m_c\|^2, & A &= \mathbb E\|d\|^2,\\
R_\pi &= \sum_e\pi_e\mathbb E\|m_c-\mathbb E[m_c\mid I^{-e},c]\|^2, &
X_\pi &= \sum_e\pi_e\mathbb E\|d-\mathbb E[d\mid I^{-e}]\|^2.
\end{aligned}
$$

The fifth score is $J_\gamma=P+\gamma X_\pi$ for $\gamma\ge0$. Every score is maximized. The [paired loss](paired-objective.md) realizes the last score under explicit sampling conditions. Averaging over deletions differs from taking their minimum.

Under the pooled law, products of one of $\{1,F,\sqrt{2}Y\}$ with arbitrary subsets of the $U_i,V_j$ form an orthonormal basis. Discard the constant, leaving $n=3\cdot 2^{p+q}-1$ dimensions. Products with the odd channel $\sqrt{2}Y$ have zero conditional mean. Each remaining mode is

$$
f=F^\ell\prod_{i\in D}U_i\prod_{j\in E}V_j,\qquad \ell\in\{0,1\}.
$$

Define its amplitude $b$, action indicator $a_f$ and deletion probability $h_f$ by

$$
b=r^\ell\prod_{i\in D}\lambda_i\prod_{j\in E}\kappa_j,\qquad
a_f=\mathbf 1\{\ell+|D|\text{ is odd}\},
$$

$$
h_f=
\begin{cases}
1 & \ell=1,\\
\displaystyle\sum_{e\in\cup_{j\in E}B_j^{\mathrm{cue}}}\pi_e & \ell=0.
\end{cases}
$$

Empty products equal one and the probability of the empty union is zero.

| Score | Eigenvalue $w_f$ | Useful eigenvalue $w_F$ |
| --- | --- | --- |
| Prediction $P$ | $b^2$ | $r^2$ |
| Action $A$ | $a_f b^2$ | $r^2$ |
| Reference $R_\pi$ | $h_f b^2$ | $r^2$ |
| Joint $X_\pi$ | $a_f h_f b^2$ | $r^2$ |
| Combined $J_\gamma$ | $(1+\gamma a_f h_f)b^2$ | $(1+\gamma) r^2$ |

**Derivation.** Each conditional mean is the corresponding product of cue signs, $H^\ell$, the action sign to the power $\ell+|D|$, and $b$. Distinct surviving products are orthogonal because some independent fair sign occurs in exactly one of them. The half difference kills even action parity. Subtracting a conditional mean keeps precisely the products involving a missing sign. Squaring, integrating and averaging the deletions gives the table. The calculation permits arbitrary mixtures of basis elements in the learned target.

## 3. Exact capacity and regret

**Theorem 1.** Choose any score above and any $1\le k\le n$. Let $N_{>}$ and $N_{=}$ count the nonconstant, purely nuisance modes ($\ell=0$, no odd motion term) with weight strictly above or equal to $w_F$. Then

$$
k_{\mathrm{possible}}=1+N_{>},\qquad
k_{\mathrm{guaranteed}}=1+N_{>}+N_{=} .
$$

Here “possible” means at least one global optimum contains $F$ in its span. “Guaranteed” means every global optimum does. At test time the decoder receives only the two exact predicted vectors, with a calibrated linear readout permitted. It has no bypass to $I$.

| Width | What an optimal representation permits | Minimum mean first-choice regret given the forecasts |
| --- | --- | --- |
| $k\le N_{>}$ | All selected functions depend only on nuisance channels. | $\delta$ |
| $N_{>}<k\le N_{>}+N_{=}$ | A tie permits both a useful span and a pure nuisance span. | Both extreme values are attainable, no universal prediction for a mixed span. |
| $k>N_{>}+N_{=}$ | The span necessarily contains $F$. | $\delta(1-\rho)$ |

**Proof.** Write $W$ for the $n$ by $k$ coefficient matrix of the target in the centered basis. Whitening gives $W^\top W=I_k$. The score is $\mathrm{tr}(W^\top G W)$ with $G=\mathrm{diag}(w_f)$. Put $h_i=(WW^\top)_{ii}$. Then $0\le h_i\le1$ and $\sum h_i=k$. Moving weight toward larger eigenvalues shows that the maximum is the sum of the $k$ largest eigenvalues, attained by their basis vectors. Equality forces all directions strictly above the cutoff into the span and excludes all directions below it. This is the Ky Fan variational principle.

Every mode containing $F$ and any additional indicator weighs strictly less than $F$, since the extra amplitudes are below one and the selection factors cannot exceed those of $F$. All modes with the odd motion term have zero weight. Thus only pure nuisance products can outrank or tie $F$. This also rules out recovering $F$ from a combination such as $FU_1$ and $U_1$ below the cutoff.

If $F$ is in the span, the same linear combination of the predicted vectors recovers its signed conditional mean. A linear readout recovers the cost difference $rH$ because the constant in $Y^2=(1+F)/2$ cancels. The probability of choosing the wrong plan relative to the informed oracle is $(1-\rho)/2$, and each mistake costs $2\delta$. With a pure nuisance span the forecasts are independent of $K_{11}$. Even a nonlinear decoder then errs half the time. At a cutoff tie either coordinate subspace can be chosen. $\square$

The result is invariant to rotations of the selected subspace. Looking for a single coordinate correlated with the physical outcome can therefore miss a successful representation.

## 4. Simultaneous distractions

### A count that grows with the number of cues

Suppose every session cue lives on the reference edge, $\pi_{00}=1$, and all nuisance amplitudes equal $s$ with $0<s<1$. For $s^3<r<s^2$, precisely the eligible one- and two-indicator products outrank $F$. No product ties it.

| Score | Number of nuisance directions above $F$ |
| --- | --- |
| $P$ | $p+q+\binom{p+q}{2}$ |
| $A$ | $p+pq$ |
| $R_\pi$ | $q+\binom q2+pq$ |
| $X_\pi$ | $pq$ |

Add one to each count to obtain the required width. In the easier regime $s^2<r<s$, a single joint feature suffices. For $p=q=1$, the joint criterion needs at most two coordinates for any positive $r$. No universal two-coordinate guarantee survives additional channels.

### A higher-order reversal

Take one action cue $U$ and two session cues $V_1,V_2$ stored on distinct edges. Use uniform deletion, amplitudes $9/10$ and $r=1/2$. Under $X_\pi$,

$$
w_{UV_1}=w_{UV_2}=\frac{(9/10)^4}{3}
< w_F=\frac{1}{4}
< w_{UV_1V_2}=\frac{2(9/10)^6}{3}.
$$

Each action–session product alone loses to the useful feature. The three-indicator product is affected by two possible deletions and wins. It is the only mode above $F$, so one coordinate fails and two suffice. These are exact fractions for a constructed probability law. There is no measured robot performance here.

### When an extra loss term can help

A nuisance of squared amplitude $b^2$ outranks the useful mode for $J_\gamma$ exactly when

$$
b^2-r^2>\gamma(r^2-a_f h_f b^2).
$$

A command-only cue with $h_f=0$ can be suppressed by increasing $\gamma$. A nuisance that is both action-sensitive and erased on every chosen deletion has $a_f h_f=1$. If $b>r$ it remains above $F$ at every finite nonnegative coefficient. Changing the loss weight cannot replace missing capacity. Tuning must therefore include nuisance products, separate deletions and a direct physical estimator.

### How much can the paired loss save?

**Corollary 1.** With the same finite basis and a fixed deletion law, the guaranteed width for $J_\gamma$ is nonincreasing in $\gamma$. Its minimum over finite $\gamma\ge0$ is exactly the guaranteed width for $X_\pi$.

**Proof.** Divide each nuisance weight by $1+\gamma$. The useful weight becomes $r^2$. The normalized nuisance weight is a weighted average of $b^2$ and $x_f=a_f h_f b^2\le b^2$, decreasing weakly to $x_f$. Every nuisance with $x_f\ge r^2$ stays above or tied with the useful mode. Every remaining nuisance falls strictly below it once

$$
\gamma>\gamma_*=
\max\left(\{0\}\cup
\left\{\frac{b^2-r^2}{r^2-x_f}:x_f<r^2\right\}\right),
$$

where the maximum ranges over pure nuisance products. There are finitely many of them. Theorem 1 now gives the claim. At the boundary, count ties explicitly. $\square$

For the common-amplitude regime $s^3<r<s^2$ with $p,q\ge1$ and reference-only deletion, $\gamma_*=s^2/r^2-1$. The strongest removable nuisances are individual indicators. Above that value the required width is $pq+1$. The $pq$ action–session products are irreducible by reweighting.

In the [three-cue example](#a-higher-order-reversal) all seven nuisance products outrank $F$ under ordinary prediction. The last removable competitors are $UV_1,UV_2$, with $\gamma_*=4061/313$. At $\gamma=13$ only the triple product outranks $F$. Thus the [paired loss](paired-objective.md) reduces the guaranteed width from **eight to two** in this constructed law at an attainable population optimum. The remaining lead over each pair is only $1/1250$ in the unnormalized score. Even a small estimation error can reverse that ordering. The coefficient illustrates the algebra. A robot application would need an independent choice of coefficient. The [exact check](check_capacity.py) also recovers the cutoff directly from the probability tables, without using the formula for product weights.

## 5. More than one physical quantity

The one-signal count extends directly to several independent, orthogonal physical modes **when they are eigenvectors of the same score operator**. For a required set $D_*$ of such directions let $w_*=\min_{i\in D_*} w_i$. All optimal spans contain the full set exactly when

$$
k\ge \#\{i:w_i\ge w_*\}.
$$

This follows by applying the cutoff argument at the weakest required eigenvalue. Count all centered basis directions, including zeros when $w_*=0$. At an unresolved tie a required direction can be omitted. This is a span-recovery statement. A particular decision may need fewer directions. Correlated observations need a new spectrum or an explicit perturbation bound.

[What survives imperfect predictors, perturbations and direct controls](decision-bounds.md).
