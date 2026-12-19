# P1d · Which futures are determined by past interactions?

19 December 2026 · [Protocol](preload-lock.md) · [Measurements](preload-results.md) · [Code](../experiments/preload/README.md)

A body and a support have separately appeared in the history. Their joint response is missing. A memory might still predict the result of a small command exactly, and be unable to resolve the outcome of a larger one even with ideal sensors. This note gives a test for that distinction, an achievable worst-case bound and a local statistical rate. Its assumptions describe one class of physical systems.

## 1. Information in the record and in the representation

Let $H$ include the commanded forces, relative measurements and supplied graph of pair identities. We freeze training data, model weights and any reference projection before evaluating a new family. For a law class $\mathcal W$, a clean record $h$ restricts the possible future of action $a$ to

$$
\mathcal Y_a(h)=\{Y_a(w) : w\in\mathcal W,\ H(w)=h\}.
$$

With bounded errors replace equality by consistency with the measurement bands. A point is identifiable exactly when the set is a singleton. For a deterministic representation $Z=E(H)$ the set for $z$ is the union over all compatible histories with that code. Compression can enlarge this set. A predictor cannot shrink it by drawing a random latent independent of the hidden family conditional on the record.

Under a **specified population law** with finite second moments, write $m(H)=\mathbb E[Y\mid H]$. For any fixed forecast $f(Z)$ and $D$ response coordinates,

$$
D\,R(f)=
\mathbb E\|Y-m(H)\|^2
+\mathbb E\|m(H)-\mathbb E[Y\mid Z]\|^2
+\mathbb E\|\mathbb E[Y\mid Z]-f(Z)\|^2 .
$$

This follows by nested conditional expectation and orthogonality. It separates population uncertainty, information lost in the code and prediction error given the code. Without estimating the optimal code readout, differences from the mechanical posterior measure only a combination of the last two terms, plus quadrature, sampling and finite-sample error. The analysis in `readout.csv` keeps the empirical cross term. It cannot attribute a failure solely to the encoder.

## 2. A sharp interval for an unobserved pair

**Assumptions.** A finite bipartite graph has one potential $P_i$ per body and $T_j$ per support, each in a known compact interval. Every historical sample on edge $(i,j)$ is a known continuous nondecreasing function of the single difference $g_{ij}=T_j-P_i$. The observed band is a closed interval and may have zero width. The only other constraints are the vertex boxes. Repeated commands and unequal numbers of samples are allowed. The target is $(0,0)$ and has no edge in the observed graph.

**Proposition 1.** Invert each sample band and intersect all the resulting intervals on its edge. An empty intersection rules out the record. Write the remaining edge intervals as $[a_{ij},b_{ij}]$, using the vertex boxes to obtain finite endpoints. Add a datum vertex with potential zero. Insert these arcs in a directed graph.

| Arc | Length |
| --- | ---: |
| $P_i\to T_j$ | $b_{ij}$ |
| $T_j\to P_i$ | $-a_{ij}$ |
| Datum to vertex $v$ | Upper box limit of $v$ |
| Vertex $v$ to datum | Minus lower box limit of $v$ |

The constraints are feasible if and only if there is no negative cycle. With shortest path distance $d$, the **entire** feasible target interval is

$$
[L,U]=[-d(T_0,P_0),\,d(P_0,T_0)] .
$$

**Proof.** Each arc $i\to j$ of length $b$ represents $\theta_j-\theta_i\le b$. Summing gives every path bound and rules out negative cycles. Conversely, in the absence of such cycles, potentials $\theta_v=d(r,v)-d(r,\mathrm{datum})$ satisfy every arc by the triangle inequality. The datum connects to all vertices. Roots $P_0$ and $T_0$ attain the upper and lower bounds respectively. Convex interpolation of the two assignments preserves every constraint and realizes every intermediate gap. Flat portions of a sensor curve contribute inequalities. The proof uses classical difference constraints.

**Corollary for the two springs.** Put $B_t(u)=u(1-\exp(-t/\tau))$. An inactive noiseless record at its last time $t$ gives $g\ge B_t(u)$. A strictly engaged sample uniquely determines $g$ by monotonicity on the active branch, proved below. Thus a path of engaged pairs fixes the missing difference by telescoping. For the three-edge chain the value is $g_{0r}-g_{rr}+g_{r0}$. If one feasible assignment lies strictly inside the boxes and all inactive inequalities are slack there, a disconnected engaged graph leaves the gap ambiguous. Shift the component of $P_0$ by a sufficiently small amount of either sign. All equalities are unchanged. Strictness keeps the other constraints feasible. On boundaries the full interval test is needed.

For query force $u$ sampled up to time $t_f$, its clean sampled trajectory is identified if and only if

$$
 L=U\quad\text{or}\quad B_{t_f}(u)\le L .
$$

Indeed every sample is then fixed. Otherwise the two endpoint worlds already differ at $t_f$. The same history can determine one action without determining the physical gap or the other actions.

## 3. Exact conditional worst-case error

**Proposition 2.** Let $Y(g)$ concatenate any chosen action and time coordinates, all monotone in the same scalar gap (the sign may vary by coordinate). Over all unrestricted point forecasts at this fixed history, the smallest possible worst-case MSE is

$$
 \inf_p\ \sup_{L\le g\le U}\frac{\|Y(g)-p\|^2}{D}
 =\frac{\|Y(U)-Y(L)\|^2}{4D}.
$$

**Proof.** The average loss at the two attainable endpoints is the displayed value plus the squared distance to their midpoint divided by $D$. This also applies in expectation to randomized forecasts. Conversely every coordinate lies between its endpoint values, so the midpoint attains the bound. The midpoint need not itself be a valid physical trajectory. If forecasts must lie on the physical curve, the expression remains a lower bound. After an arbitrary embedding the two-point lower bound survives, while midpoint sharpness requires the coordinate range condition.

The result is a worst case over compatible settings for **one** record. Averaging this radius over different histories does not give a lower bound on mean risk under the uniform training prior. In particular there is no contradiction when a population Bayes estimate scores lower.

**Noisy readings.** Gaussian noise has full support. A finite noisy record alone cannot make the unknown setting exactly known under a continuous prior. An optional simultaneous confidence set follows from bands of half-width $\sigma\Phi^{-1}(1-\alpha/(2m))$ for $m$ scalar readings with Gaussian marginal errors of known scale. The union bound gives at least $1-\alpha$ coverage for the entire vector of true readings for each fixed world. On that event the target gap and all its clean future coordinates are included together. This coverage is unconditional over measurement noise. It is neither conditional calibration at every observed history nor a posterior probability statement. An empty feasible set counts as a miss. The reported width is conditional on nonemptiness.

## 4. Onset of contact and a local fourth-root limit

Take $\tau\dot z+z+\kappa(z-g)_+=u$ with $z(0)=0,\ \kappa>0$. Before contact $z=B_t(u)$. Set $r=1+\kappa$ and $t_*=-\tau\log(1-g/u)$ when $g<u$. For $t>t_*$, solving the linear equation and differentiating gives

$$
 z=g+\frac{u-g}{r}(1-e^{-r(t-t_*)/\tau}),\qquad
 \partial_g z=\frac{\kappa}{r}(1-e^{-r(t-t_*)/\tau}).
$$

For the derivatives the contribution from moving $t_*$ is essential. The response is strictly increasing with $g$ while engaged, and flat above the contact threshold. Set $h=B_{t_f}(u)$. As $\delta=h-g\downarrow0$, the final derivative is $\kappa\delta/(u-h)+O(\delta^2)$. Integrating from $h-\delta$ to $h$ yields

$$
 B_{t_f}(u)-z(t_f,h-\delta)=\frac{\kappa}{2(u-h)}\delta^2+O(\delta^3).
$$

For a fixed finite sampling grid, only the last sample changes when $\delta$ is small enough.

**Proposition 3.** A one-sided subfamily of the intermediate layout has minimax prediction MSE of order $n^{-1/2}$ with $n$ independent repetitions of the same noisy design for the same world, including the first-contact boundary. Its resolvable separation in the physical adjustment is of order $n^{-1/4}$. This rate concerns a fixed neighborhood on the engaged side with the other settings specified by the subfamily.

**Construction.** Start at $P_i=2,\ T_j=5$ except $T_1=2+h$, where $u=3.15$ and $t_f=1$. Lower $(P_0,T_1,T_2,P_2)$ together by $\delta$. For small positive $\delta$ every active edge outside A's middle is unchanged, and the other changed gaps are observed only below contact. Only that middle sample distinguishes the alternatives. Meanwhile $g_{00}=3+\delta$ and the 6.2 N terminal query changes linearly to first order. All settings stay in their boxes.

**Lower bound.** Under independent Gaussian errors of variance $\sigma^2$, let $\Delta H$ be the clean history difference between adjustments zero and $\delta$. The divergence of the two laws for $n$ repetitions is $n\|\Delta H\|^2/(2\sigma^2)=\Theta(n\delta^4)$. The optimal equal-prior testing error is $\Phi(-\sqrt n\|\Delta H\|/(2\sigma))$. Map any forecast to its nearest future among these two. A wrong decision implies squared loss at least $\|\Delta Y\|^2/(4D)$. With $\delta=c n^{-1/4}$ for fixed positive $c$, the testing error stays bounded away from zero and $\|\Delta Y\|^2=\Theta(\delta^2)$. This gives the claimed lower rate.

**Matching upper bound.** Let $F(\delta)$ be the final response deficit. In a sufficiently small fixed interval $[0,\epsilon]$, $F'(s)\ge c_0s$ for some $c_0>0$. Hence $|F(a)-F(b)|\ge c_0|a-b|^2/2$. Average the final noisy deficits, clip the mean to $F([0,\epsilon])$, and invert $F$. Its expected squared adjustment error is at most $2\sigma/(c_0\sqrt n)$ by contraction of clipping and Cauchy–Schwarz. The query vector is Lipschitz on this interval, giving the same upper rate for MSE.

At a regular engaged point the first derivative stays positive, yielding the usual inverse-linear MSE in $n$. Halving a small separation therefore costs asymptotically 16 times the repetitions at onset and four times under regular contact for equal testing error. These are ratios calculated from the response curve, ignoring integer rounding. On a strictly inactive interval some different query futures remain observationally identical for every $n$. Changing the force, acquiring a new route or changing the time grid is a different experiment.

## 5. Population transfer

The separate shimming construction in the [protocol](preload-lock.md) chooses a population orientation $b\in\{-1,+1\}$ and symmetric adjustment $s$. In the weak layout all observed active edges within the shifted component keep their gaps. Changes across its boundary remain below contact. The visible C route depends on $s$, while the target gap is $3-bs$. Thus both populations have identical input laws and identical marginal future laws, yet assign different futures to the same $s$. Adding matched sensor noise preserves the collision.

For either orientation the conditional mean of a hard action depends on the visible C response. For example, the C terminal on $(3,0)$ increases strictly with $3-s$ and the hard target terminal increases strictly with $3-bs$. Their covariance is positive in one orientation and negative in the other by the independent-copy covariance identity. Independent sensor noise leaves these covariances unchanged. No single conditional mean is correct in both populations. Unlabelled weak records cannot determine which conditional law to use. The average risk of a fixed predictor over the two populations is at least $\mathbb E\|Y_+(s)-Y_-(s)\|^2/(4D)$ by coupling the same $s$ and sensor noise. This bound uses a constructed alternative population, not the independent main law. Placing the high command on the A middle breaks this particular equality of records.

## 6. Scope relative to prior work

- [Dechter, Meiri and Pearl](https://cse.unl.edu/~choueiry/Documents/DechterMeiri-AIJ.pdf) give classical path closure for difference constraints. [Chen, Xi and Yu](https://arxiv.org/abs/2409.03980) treat entry-specific estimation for incomplete additive and low-rank matrices using flows. The graph mathematics has clear precedents.
- [Tan et al.](https://arxiv.org/abs/2607.27017) separate raw recoverability and latent decoding of physical parameters. [Zhang et al.](https://arxiv.org/abs/2607.22430) study conditions on a data collection policy and controlled latent identification. [Sengupta and Wang](https://arxiv.org/abs/2612.11970) examine how a contact observation changes forecasts with matched action marginals. A broad claim to introduce identifiability or counterfactual contact evaluation would be untenable.
- [Bayesian inference for clearance dynamics](https://doi.org/10.1016/j.ymssp.2025.112891), [domain adaptation impossibility](https://proceedings.mlr.press/v9/david10a.html) and [nonregular statistical rates](https://arxiv.org/abs/1209.4177) also have precedents.

The candidate contribution is narrower. Compute the compatible **action futures** for an unseen pair under partially censored physical histories, exhibit attaining worlds and a sharp trajectory risk, then connect a matched intervention to the rate at which an otherwise missing interaction becomes observable. The second-law pilot tests whether current predictors exploit the distinction. This targeted comparison does not establish priority, generality across physical domains, or an improvement to JEPA training.
