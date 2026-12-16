# How much does a memory lose?

[Overview](../README.md) · [Problem](problem.md) · [Method](method.md) · [Evaluation](evaluation.md) · [Prior work](related-work.md)

The results below concern information available to a decision maker. They hold for any encoder, learned or analytic. The proposed JEPA has no privileged status in these proofs. The minimax and matrix-completion ingredients have established precedents. The derivations here specify the exact claims to check in this setting.

**Scope after review.** Proposition 2 optimizes over unrestricted decision rules for each objective. A model decoding one predicted vector with a linear cost can have strictly larger worst-case regret, as the [three-vector example](review.md#a-counterexample-to-treating-the-bound-as-a-model-guarantee) shows. For the expected regret reported in the study, use the [average-case decomposition](review.md#what-changes-when-the-primary-score-is-average-regret). The [separate finite model](reference-information.md) analyzes a specific population learning criterion.

## 1. Two sources of ambiguity

Fix the two plans and the physical feature map. A **case** specifies a physical instance and an admissible realization of its pre-decision evidence. For an observed record $m$, let

$$
\mathcal D(m)=\{d_\theta:\text{some admissible case under }\theta\text{ produces }m\},
\qquad d_\theta=\mathbb E_\theta[\phi(Y^a)-\phi(Y^b)].
$$

Assume a nonempty bounded set and take its closure when computing suprema. The expectation of a difference uses only the marginal means. No joint distribution of simultaneous potential outcomes is needed.

- With $m=I$, all the permitted evidence is retained. Residual ambiguity comes from the observation process and the model class.
- With $m=M(I)$, different histories may map to the same record. Then $\mathcal D(I)\subseteq\mathcal D(M(I))$ for each $I$. Compression cannot reduce worst-case ambiguity relative to this full-information benchmark.

This is a set-based notion. Full-support noise can make exact compatibility vacuous. Use an explicit bounded error model for worst-case statements, or report separate distributional estimates. A continuous encoder may also be injective on a finite sample. An absence of observed collisions provides no evidence of robust sufficiency.

## 2. First-decision regret for a fixed objective

Write $[x]_+=\max(x,0)$. For a given weight $w$ define

$$
A=\sup_{d\in\mathcal D(m)}[w^\top d]_+,\qquad
B=\sup_{d\in\mathcal D(m)}[-w^\top d]_+.
$$

These are the worst regrets of choosing $a$ and $b$, respectively. Nature knows the decision rule but does not see a private random draw. Let $p$ be the probability of choosing $a$.

**Lemma 1.** The best deterministic worst-case regret is $\min(A,B)$. The best randomized worst-case expected regret is

$$
V_{\mathrm{mix}}(m,w)=\frac{AB}{A+B},\qquad p^*=\frac{B}{A+B}
$$

when $A+B>0$. If both are zero every choice has zero regret.

**Proof.** Each compatible contrast has one sign, so at most one plan incurs positive regret. The supremum over cases of the expected loss is exactly $\max(pA,(1-p)B)$. Restricting $p$ to the endpoints gives the deterministic result. Equalizing the two terms gives the randomized result, including one-sided cases. $\square$

The rule is a mathematical lower benchmark. We do not propose randomized operation on a robot. A deterministic action is justified without error across the compatible set exactly when at least one of $A,B$ vanishes. This includes ties.

## 3. What a goal-independent record must preserve

Let the objective arrive **after** the record is fixed. For this section only, allow every $w$ in the Euclidean unit ball. Write $V_1(m,w)$ for deterministic optimal worst-case regret from Lemma 1 and $V_2(m,w)$ for its randomized counterpart. Define

$$
\mathcal R_k(m)=\sup_{\|w\|_2\le 1} V_k(m,w), \qquad k\in\{1,2\}.
$$

The objective is known when choosing the action. The best decoder may differ for different objectives. The supremum measures the hardest objective for a given record.

**Proposition 2.** Both values admit a characterization in terms of pairs of action contrasts confused by the memory.

$$
\boxed{
\mathcal R_k(m)=
\sup_{u,v\in\mathcal D(m)}
\min_{0\le t\le 1}\left\|t^k u-(1-t)^k v\right\|_2
}
$$

For deterministic choices this is the greatest distance from the origin to a segment joining $u$ to $-v$. For randomized decisions the segment is replaced by a quadratic curve.

**Proof.** For nonnegative $x,y$ put $h_1(x,y)=\min(x,y)$ and $h_2(x,y)=xy/(x+y)$, with $h_2(0,0)=0$. Both are continuous, nondecreasing in each argument, and satisfy

$$
h_k(x,y)=\min_{t\in[0,1]} t^k x+(1-t)^k y.
$$

For the second identity at $k=2$, differentiate or complete the square. For fixed $w$, the two suprema in Lemma 1 can be approached by separate contrasts. Thus $\mathcal R_k$ equals the supremum over ordered pairs $u,v$ and weights $w$ of

$$
h_k([w^\top u]_+,[-w^\top v]_+).
$$

Fix a pair and write $q_k(t)=t^k u-(1-t)^k v$. If either positive part is zero the expression vanishes. Otherwise it equals $\min_t w^\top q_k(t)$, bounded above by $\min_t\|q_k(t)\|_2$. It remains to attain this bound. Take a minimizing $t_*$ and put $r=q_k(t_*)$. If $r=0$ the upper bound already proves equality.

For $k=1$, $r$ is the closest point of the segment to zero. For any point $z$ on the segment the derivative of $\|r+s(z-r)\|^2$ at $s=0$ from the right is nonnegative. Hence $r^\top z\ge\|r\|^2$. The unit weight $w=r/\|r\|$ makes both endpoint projections at least $\|r\|$, attaining the bound.

For $k=2$ and $r\ne0$, both $u$ and $v$ are nonzero. The derivative of $\|q_2(t)\|^2$ at zero is $-4\|v\|^2$ and at one it is $4\|u\|^2$, so the minimum is interior. Use $w=r/\|r\|$, $x=w^\top u$, $y=-w^\top v$. Stationarity gives $t_*x=(1-t_*)y$. Also $t_*^2x+(1-t_*)^2y=\|r\|>0$, so $x,y$ are both positive. The convex scalar quadratic $t^2x+(1-t)^2y$ is minimized at $t_*$. Its minimum is $\|r\|$, as required. Taking the supremum over pairs finishes the proof. $\square$

**Corollary 3.** A record permits zero regret for every such objective if and only if all its nonzero compatible contrasts lie on a single positive ray. An all-zero set also has zero regret.

Indeed, for two nonzero vectors the displayed minimum vanishes exactly when one is a positive multiple of the other. Zero contrasts impose no preference. The direction here belongs to the **physical action contrast**. The coordinates of a latent code may change under reparameterization.

Consequences and limits follow directly.

- If all compatible vectors have unit norm, the deterministic value is half their Euclidean diameter. For a pair of unit vectors the segment is closest to the origin at its midpoint.
- For a smaller family of real robot objectives, the full-ball value is an upper bound. The ray condition remains sufficient and may cease to be necessary. Use Lemma 1 on the actual goals.
- Exact magnitudes can matter again for value prediction, action-dependent penalties outside the features, or combining plans. The result is binary and tied to the declared feature scales.
- With adversarial record perturbations of norm at most $\rho$, records within $2\rho$ share an admissible midpoint. The corresponding pair expression lower-bounds the worst regret at that midpoint, assuming all other decision inputs coincide. This gives a [training hypothesis](method.md#5-a-testable-consequence-for-the-encoder) under an explicit perturbation model.

### A bound for an implemented predictor

Let a learned model output $\hat d$ and choose the cheaper plan according to $w^\top\hat d$. For $\|w\|\le1$ its regret on a particular instance satisfies

$$
R_\theta(\hat a,w)\le\inf_{\lambda\ge0}\|d_\theta-\lambda\hat d\|_2
\le\|d_\theta-\hat d\|_2 .
$$

If the model chooses incorrectly the true and predicted signed gaps have opposite weak signs. Thus $|w^\top d_\theta|\le |w^\top(d_\theta-\lambda\hat d)|$ for every $\lambda\ge0$. Cauchy–Schwarz gives the bound. A correct choice has zero regret. The first quantity is distance to a ray, including the origin. It is an upper bound for a particular decoder, distinct from the optimal worst-case value in Proposition 2.

## 4. A slider with a hard stop

This is a constructed noiseless example in dimensionless units. All numbers are exact consequences of stipulated equations. None are measurements.

An actuator has positive gain $b_i$ and an environment transmits a positive fraction or amplification $s_j$. The slider starts at zero, moves at constant speed and stops at one.

$$
x_{ij}(t,u)=\min\{1,t u g_{ij}\},\qquad
g_{ij}=b_i s_j,\quad u\in\{1,2\},\quad 0\le t\le1.
$$

The target pair is $(1,1)$. Choose the command minimizing $(x_{11}(1,u)-1/2)^2$. Source episodes use both commands on the three other pairs. The initial reading and equality relations are identical across worlds. The endpoint record contains both final positions per source, with no speed or time-to-stop channel.

| Possible world | $(b_0,b_1,s_0,s_1)$ | $g_{00}$ | $g_{10}$ | $g_{01}$ | Hidden $g_{11}$ | Best command |
| --- | --- | --- | --- | --- | --- | --- |
| L | $(2,1/2,2,1/2)$ | 4 | 1 | 1 | $1/4$ | 2 |
| B | $(2,1,2,1/2)$ | 4 | 2 | 1 | $1/2$ | 1 |
| S | $(2,1/2,2,1)$ | 4 | 1 | 2 | $1/2$ | 1 |
| R | $(2,1,1,1/2)$ | 2 | 1 | 1 | $1/2$ | 1 |

**Proposition 4.** On this four-world family, a memory restricted to source endpoints incurs worst-case regret at least $1/16$ for deterministic choices and $1/20$ for randomized choices. Both bounds are sharp. A memory retaining one suitably timed observation on each of the three support edges attains zero regret. Omitting any one of these three histories restores the lower bounds, even if all remaining trajectories are kept.

**Proof.** Every source gain is at least one. All source endpoints are one for both commands, hence all source endpoint costs and their differences coincide. In L the costs of commands 1 and 2 are $(1/16,0)$. In B, S and R they are $(0,1/4)$. Lemma 1 gives $A=1/16$, $B=1/4$ and $p^*=4/5$ for choosing command 1, so the optimal mixed worst-case regret is $1/20$. These are unnormalized squared costs. Equivalently the feature vector is $(x^2,x)$ and the objective $(1,-1)$ plus a common constant. Dividing the weights by their norm rescales regret equally.

At $t=1/16$ every source is still moving, since $t u g_{ij}\le 1/2$. Recover each source gain as $x_{ij}(t,u)/(tu)$. The missing response follows from

$$
g_{11}=\frac{g_{10}g_{01}}{g_{00}}.
$$

This recovers the optimal decision in all four worlds. For necessity compare L with B after removing edge 10, L with S after removing 01, or L with R after removing 00. In each comparison the two remaining gain values, and therefore their entire traces, coincide. The target optimum flips. The same worst-case lower bounds apply. $\square$

**What this separates.** The mechanism is multiplicative before clipping, yet every observed terminal action gap is zero. A time-to-stop measurement could also solve the example. The claim concerns information discarded by the specified endpoint summary. Even a small analytic observer with access to the early trace solves the task. This example cannot establish a neural advantage.

## 5. How far does the reconstruction extend?

Suppose a positive response follows $\log g_{ij}=\alpha_i+\beta_j+\xi_{ij}$ with $|\xi_{ij}|\le\kappa$. On the three source edges, log-response estimates have errors bounded by $\delta_e$. For the estimate $\hat g=\hat g_{10}\hat g_{01}/\hat g_{00}$,

$$
|\log g_{11}-\log\hat g|
\le 4\kappa+\delta_{10}+\delta_{01}+\delta_{00}=B_g .
$$

Subtract the three signed source equations from the target equation. The node terms cancel and four interaction terms remain. Under only independent box restrictions on residuals and errors, the extremes can align. No such restriction is implied by a low training loss.

On a longer observed path of odd length $L$, alternating signs cancel internal node terms. The analogous bound is $(L+1)\kappa+\sum_e\delta_e$. Several valid paths give intersecting intervals for the same response. Shared edges make them dependent. Empty intersection falsifies at least one stated bound or correspondence. Agreement cannot rule out an unseen interaction unique to the target.

For the slider, the interval $[\hat g\exp(-B_g),\hat g\exp(B_g)]$ can be mapped to action gaps. For $0<g\le1/2$, the gap at goal $1/2$ is $g(1-3g)$, with a choice reversal at $1/3$. Within this range an interval entirely on one side permits a decision even if the gain remains uncertain. Intervals extending beyond the unclipped range require the original piecewise cost.

Finally, if the two target nodes lie in separate components, adding a constant to all body log factors in one component and subtracting it from its environment log factors leaves every observed gain unchanged while moving the missing gain. This argument assumes unrestricted positive factors and no additional observations. Even the full connected case fails without structure on unobserved interactions.
