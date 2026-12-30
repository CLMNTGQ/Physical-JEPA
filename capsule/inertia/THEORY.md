# A capsule as a response function

The support encoder writes one finite message before it knows the body or command. Which differences between possible bodies must that message preserve? This note separates a mechanical composition rule, a finite-dimensional distortion identity and the empirical choices used in the pilot.

## 1. Why a simple spring can reverse a prediction

For initial displacement zero, speed $v$, damping $c=3$ and an underdamped spring,

$$
x(t;m,k,v) = v\, e^{-ct/(2m)}\frac{\sin(\omega t)}{\omega}, \qquad
\omega^2 = \frac{k}{m}-\frac{c^2}{4m^2}.
$$

Let $D(m)=x(m,k_A)-x(m,k_B)$ at a common speed and time. The effect of substituting $m'$ for $m$ equals

$$
D(m')-D(m)=\int_m^{m'}\int_{k_B}^{k_A}
\partial^2_{u,k}x(t;u,k,v)\,dk\,du.
$$

This mixed derivative can change sign with the oscillation phase. On the [matched range check](results/signs.csv) the high-mass, low-stiffness range gives the opposite sign from the high-mass, high-stiffness range on all 128 spring families. The velocities only rescale this law. There are 128 distinct comparisons here. These matched coordinates probe the training ranges and are independent of any claim about learned extrapolation.

## 2. A mass change acts on the whole response

Take a linear time-invariant support with zero internal state. Let $Z(s)$ denote its dynamic stiffness, including the damping force per displacement. For initial velocity $v$ and point mass $m$, the Laplace transform $H_m=X_m/v$ satisfies

$$
(ms^2+Z(s))H_m(s)=m.
$$

Only the point mass changes. Eliminating the unknown support gives

$$
H_{rm}(s)=\mathcal T_r(H_m)(s)
=\frac{r H_m(s)}{1+(r-1)s^2 H_m(s)} .
$$

This formula permits internal **linear** coordinates, including memory and secondary masses, when the same support remains attached. It requires the initial-velocity normalization above. A threshold spring can invalidate it. Measurement noise, discrete sampling and a biased ratio estimate can each damage the result.

For $u=s^2H$ write $g_r(u)=ru/[1+(r-1)u]$. Direct substitution gives

$$
g_1(u)=u,\qquad g_a(g_b(u))=g_{ab}(u),\qquad
g_r(u)-g_r(w)=\frac{r(u-w)}{[1+(r-1)u][1+(r-1)w]} .
$$

These identities hold where denominators are invertible. A change followed by its inverse recovers the response in exact arithmetic. The last identity shows why a small encoding error in a mode can become large after a change of partner.

### Discrete realization and implementation correction

The code uses a causal convolution. Let $h_j=x(j\Delta t)/v$, $h_0=0$ and $v_j=(h_j-h_{j-1})/\Delta t$. The velocity here is normalized. Define

$$
C(h,y)_n=\Delta t\sum_{j=1}^n v_j(h)\,v_{n+1-j}(y).
$$

The sampled model solves $y-h=(r-1)(h-C(h,y))$. Use the generating series with coefficients $v_j-v_{j-1}$, taking $v_0=0$. Apply $g_r$ by triangular division and cumulatively sum twice, multiplying by $\Delta t$. The ratio identities hold for these truncated series when the constant term of the denominator is nonzero. Continuous-time physical accuracy still has a sampling error.

The first development implementation transformed the velocity series directly. It failed free motion and the convolution identity. We discarded those outputs, corrected the difference order, added regression tests and reran all forecasts. No threshold or metric changed. See [the implementation](mass.py) and [tests](test_mass.py).

### Estimating the ratio

For each training family let $h$ use a 0.15 m/s support trace, and $y$ the 0.24 m/s training future on that support, both normalized. Stack both supports and all samples. With $b=h-C(h,y)$ the least-squares ratio proxy is

$$
\hat r = \operatorname{clip}_{[0.5,1.5]}
\left(1+\frac{\langle b,y-h\rangle}{\langle b,b\rangle}\right).
$$

At deployment the body packet retrieves the mean of the eight nearest training proxies. No mass label enters this arm. The body encoder observes the standard support, so hidden apparatus dynamics can bias the inferred mass on an unseen mechanism.

The [two-message follow-up](COMMON.md) tried to remove this effect. Let $b,s$ now denote the normalized weak body and support traces and use reference mass one. Subtract the two dynamic stiffness equations and multiply by their responses. In the time domain, with $*$ denoting convolution,

$$
b-C(b,s) = r\,[s-C(b,s)] + (Z_s-Z_b)*(b*s).
$$

Projecting out $b*s$ removes a constant stiffness difference. A second version also profiles over a relaxation difference. Even small errors in the recovered weak traces can then perturb the inferred slope. This branch failed the mobile test at 16 bits.

## 3. Encode the response before the partner is known

Let $f$ be the vector of displacement per unit launch speed at a fixed horizon for $K$ possible mass ratios. The writer computes this curve from the support alone using the shared operator. The code need only preserve responses over a defined set of queries. In our experiment $K=17$ and the horizon is 200 ms. The grid is an approximation to a continuous range. The reader interpolates inside it.

Write $e=f-\hat f$ for the coding residual and $P=I-\mathbf{1}\mathbf{1}^\top/K$. Let $i,j$ be independent uniformly sampled anchor indices. Then

$$
\mathbb E[(e_i-e_j)^2]
=2\left(\frac1K\sum_i e_i^2-\left(\frac1K\sum_i e_i\right)^2\right)
=\frac2K\|Pe\|^2.
$$

The identity follows by expanding the square. For $W=I+(\sqrt{1+\gamma}-1)P$, the facts $P^2=P=P^\top$ give

$$
\frac1K\|We\|^2=\mathbb E[e_i^2]+\frac{\gamma}{2}\mathbb E[(e_i-e_j)^2].
$$

This makes the tradeoff explicit. A common shift of the entire curve affects the first term but cancels in the second. We set $\gamma$ from the training variation only. We quantize principal components of $Wf$ and apply $W^{-1}$ at readout. This is a practical approximation. Neither principal components nor the scalar allocation are guaranteed optimal for a small finite codebook.

The identity is about a **single support** and uniform independent anchors. Measured swaps are coupled and concentrate on a narrower range. A signed difference between two supports can add or cancel coding errors. The experiment therefore reports both [operator fidelity](results/fidelity.csv) and [actual prediction error](results/curve_scores.csv).

### Proposed extension to a JEPA loss

For a declared distribution over partner changes with weights $w_{ij}$ on unordered pairs, define the graph Laplacian $L$ by $e^\top L e=\sum_{i<j} w_{ij}(e_i-e_j)^2$. Replacing $P$ by this quadratic form can weight feasible substitutions. A candidate for training with quantization would combine (i) the existing action-conditioned JEPA loss with an EMA target, (ii) an error on the difference of responses under two partner assignments, and (iii) a hard message budget. A separate body consistency term could require the same body to retain an equivalent code across different reference rigs, when such observations legitimately exist. The current training archive does not supply matched body identities across those rigs. This extension remains untested.

## 4. Prior work and scope

- [Şanlıtürk, 2002](https://web.itu.edu.tr/sanliturk/Publications/Esda2002_APM_028.pdf) derives frequency response updates for structural modifications. The mass rule is an instance of established mechanics.
- [Misra, Goyal and Varshney](https://arxiv.org/abs/0811.3617) study distributed quantization for computation. The fidelity objective can depend on what the receiver will compute.
- [MIONet](https://arxiv.org/abs/2202.06137) learns operators with multiple input functions. [Neary and Topcu](https://arxiv.org/abs/2212.00893) compose learned dynamical subsystems using physical structure.
- [PhyLatent](https://arxiv.org/abs/2608.05720) considers physical distinctions in JEPA objectives. [Kaszyński](https://arxiv.org/abs/2604.03266) already studies discrete physical messages queried with new velocities.

The candidate contribution is the combination of independently rate-limited components, a late substitution test and a loss designed for partner changes. The test does not establish priority, superiority over these methods or gains from an end-to-end JEPA objective.
