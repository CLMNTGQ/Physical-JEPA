# Which changes in an action effect persist across recordings?

[Overview](../README.md) · [Single pair](paired-objective.md) · [Width theorem](capacity.md) · [Exact check](../experiments/exact.py) · [Study design](pilot-protocol.md)

## 1. Estimand and assumptions

Take two plans A and B. Let a context be a record of the three support histories plus the initial view of a missing combination. Training alone gives access to futures for both plans on that combination. A centered, whitened feature $z$ of an observed future has $k$ outputs under the pooled, balanced law. It sees neither the record nor the action label. Write $m_c(I)$ for its conditional mean for plan $c$ and $P=\mathbb E\|m_c(I)\|^2$.

Draw an edge uniformly, keep the other two histories, and independently complete the missing source history twice conditional on the retained evidence. This gives records $i=1,2$. Make two replicas $v=1,2$ of the pair. They share the **physical evidence**, including the physical parts of both completions. Independently for each underlying nuisance marker, copy it across replicas with probability $t$, otherwise draw a fresh fair sign. Use one draw for a marker shared between the two records, and distinct draws for markers on a resampled edge. The marginal record law must be unchanged. The probability of equal signs is $(1+t)/2$.

For replica $v$ form

$$
D_v=\tfrac12\left[z(O_{1A}^v)-z(O_{1B}^v)-z(O_{2A}^v)+z(O_{2B}^v)\right],\qquad
S_t=\tfrac12\mathbb E[D_1^\top D_2].
$$

Conditional on all records, the two sets of futures must be independent across replicas, with each marginal the correct future law given its own record. Dependence between plans within a replica is allowed. In particular any hidden state uncertain given the recorded evidence must be integrated out in each replica. Sharing a single realized trajectory and recoloring it generally violates this condition. The interface at inference is one record, with no companion, observed target transition or update.

The proposed per-item loss for a predictor $p_c(I)$ uses eight branches,

$$
\ell=\tfrac18\sum_{v,i,c}\|p_c(I_i^v)-z(O_{ic}^v)\|^2
-\tfrac{\gamma}{2} D_1^\top D_2.
$$

By least squares its expectation is $k-P-\gamma S_t+\|p-m\|^2_{L^2}$. The final term uses a balanced draw of record and plan. An unrestricted optimal predictor gives score $J_t=P+\gamma S_t$ to maximize. Both target and predictor receive gradients. The target covariance is constrained. This is a joint predictive objective with a training-only target regularizer. The second term alone can be optimized without learning a predictor. A moving-average target with stopped gradients has different dynamics.

## 2. Replication theorem

**Theorem 3.** Use the [finite family](capacity.md#1-information-and-predictions), copying the independent *primitive* nuisance signs as above. Write $b_f,a_f,h_f$ for the amplitude, action parity and deletion probability in the [score table](capacity.md#2-a-score-for-each-possible-feature). Let $n_f$ count primitive nuisance signs in the conditional expectation of the mode. With arbitrary fixed deletion weights $\pi$, the eigenvalue is

$$
w_f(t)= b_f^2(1+\gamma a_f h_f t^{n_f}),
$$

with $0^0=1$ and weight zero for every odd motion mode. Thus the guaranteed width is one plus the count of pure nuisance products with $w_f(t)\ge(1+\gamma)r^2$. It is nondecreasing in retention $t$.

**Proof.** Let $d=(m_A-m_B)/2$. Conditional independence replaces each $D_v$ in the cross product by $d(I_1^v)-d(I_2^v)$. For a fixed deletion let $C_e$ subtract the conditional expectation given the retained record. Let $K_t$ be conditional averaging over nuisance rerandomization. In the independent sign family these two operators commute. Expanding the four terms, the two same-record terms are identical and the two different-record terms integrate over independent completions. The half cross moment of functions $d_f,d_g$ (here denoting their half-contrasts) therefore has bilinear form $\langle C_e d_f,K_t C_e d_g\rangle$. Each product of sign cues is an eigenfunction of rerandomization, with a factor $t$ for each primitive nuisance sign, and is centered out unless it involves the deleted edge. Distinct products remain orthogonal. Averaging over edges proves the formula. The useful mode has no nuisance sign and is always affected. Each mixed mode involving it weighs strictly less. Apply [Theorem 1](capacity.md#3-exact-capacity-and-regret). $\square$

The product law is substantive. Independent marker-specific retention rates give a product of the corresponding rates. A common coin keeping all markers together gives a single factor $t$ for any nonempty product. With correlated cues the same diagonal ordering need not hold.

## 3. A predicted reversal

Take one command cue and two session cues on different edges. For $r=1/2$, $s=9/10$, uniform deletion and $\gamma=13$, the useful direction scores $7/2$. Each action–session product scores $s^4(1+13t^2/3)\le3.4992$. The triple scores $s^6(1+26t^3/3)$. Other pure nuisance products have zero bonus. The signed difference between the useful and triple scores is

$$
g(t)=\frac{2968559-4605822t^3}{10^6},\qquad
t_*=\left(\frac{2968559}{4605822}\right)^{1/3}\simeq0.86379929452 .
$$

At one output the exact optimum keeps the useful signal below $t_*$ and excludes it above $t_*$. At equality either outcome is possible. Two outputs guarantee it throughout. Ordinary prediction needs eight. These are population statements. Close to a tie, high score accuracy need not imply subspace accuracy. At $t=1$ the second and third directions are separated by just $1/1250$.

For $t^3\ge 3r^2/(2s^6)$, the triple has bonus at least that of the physical direction and a larger base score. No finite nonnegative weight restores width one. The number 0.864 is specific to these settings.

[The independent check](../experiments/exact.py) constructs every conditional probability for the 24 outcomes and the two replica kernels, verifies the full centered 23 by 23 matrices as polynomials with rational coefficients and solves the cutoff. It does not assume the proposed mode scores when constructing the matrices.

## 4. Cheaper explanations and failure cases

- **Two-replica average.** With $\bar D=(D_1+D_2)/2$, $S_t=\tfrac12\mathbb E\|\bar D\|^2-\tfrac18\mathbb E\|D_1-D_2\|^2$. The subtraction depends on the target. For a pure noise feature averaging alone still rewards variance. This is a standard cross-product identity, with no priority claim for the identity or covariance regularization.
- **Session-independent action comparison.** Reward only agreement of each record's half-contrast across recordings and omit the subtraction between records. Then an action cue scores $s^2(1+\gamma t)$. At $t=1/2$ this exceeds $7/2$. The between-record subtraction distinguishes the two objectives here. In contrast at $t=0$ the simpler method can also work.
- **One pair, no replicas.** At $t=1$ the profiled score agrees with [Theorem 2](paired-objective.md#3-population-identity), which uses four futures. It is cheaper and uses a different predictor penalty. For $t<1$ erasing irrelevant fields in advance can also succeed if they are known. Compare with simple masking, identical augmentations and plans before attributing a gain to a latent architecture.
- **Shared residual.** If the conditional cross-covariance of future residual contrasts is nonzero, the observed score includes half its expected trace in addition to the stated conditional-mean score. For example, using exactly the same random contrast twice gives positive credit to zero-mean noise. Distinct colors alone offer no guarantee.
- **Limits of relevance.** A stable, predictable, action-dependent nuisance survives the criterion. A useful cue randomized by the experimental intervention may disappear. The result gives no reason to beat a correct Bayes rule. It predicts which outputs win under one representation constraint.
