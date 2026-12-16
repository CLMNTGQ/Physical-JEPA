# Which action effects need a shared reference?

[Overview](../README.md) · [Critical review](review.md) · [Proposed model](method.md) · [Future tests](evaluation.md) · [Precedents](related-work.md#closest-challenges-to-the-claim)

**Analytical proposal.** The following finite model gives a prediction to falsify. All quantities are derived from specified probability laws. The analysis assumes a scalar standardized target and optimal conditional expectations. It does not describe the training dynamics of any particular JEPA implementation.

The [width theorem](capacity.md) generalizes this scalar case to several simultaneous indicators and arbitrary output width. The [paired objective](paired-objective.md) gives another way to estimate the training signal when conditional records can be generated.

## 1. Why the distinction matters

Imagine that a robot's indicator light reliably changes with the commanded gait. A separate sensor reports which recording session the robot is in. The first is informative about the action. The second can be predicted from the shared reference. Neither alone tells the robot which gait will slip. With room for only one predictive feature, which signal should a learner preserve?

Consider an action effect on a future observable. Ask how much of that effect remains unexplained after removing only the history that links the body evidence to the surface evidence. This question can be asked before a particular downstream cost is specified. The answer can still favor a useless combination of cues. Section 5 identifies exactly when that happens in a finite model.

## 2. Four population objectives with one interface

Let $I$ be the full source evidence and $I^-$ the same evidence without the reference edge. Both include the same pre-action information. Two plans $a,b$ are assigned uniformly and independently of the evidence. Write $c$ for the plan, $s_a=1$, $s_b=-1$, and $O^c$ for its future observation. A single target function $z$ of the future observation has zero mean and unit variance under the pooled law. It gets no action label, history, target identifier or goal.

Define

$$
p_c(I)=\mathbb E[z(O^c)\mid I],\quad
p_c^-(I^-)=\mathbb E[z(O^c)\mid I^-],\quad
d_z(I)=(p_a(I)-p_b(I))/2.
$$

Write $d_z^-=(p_a^--p_b^-)/2$. The half difference simplifies comparison. All four criteria use the same function class and are **maximized**.

| Criterion | Score | What it rewards |
| --- | --- | --- |
| Prediction | $P=\mathbb E[p_c(I)^2]$ | Any predictable feature |
| Action | $A=\mathbb E[d_z(I)^2]$ | A difference between commands |
| Reference | $R=\mathbb E[(p_c(I)-p_c^-(I^-))^2]$ | Any predictive contribution of the reference |
| Action and reference | $X=\mathbb E[(d_z(I)-d_z^-(I^-))^2]$ | The part of an action contrast explained by the reference |

For fixed $z$ the minimum population squared prediction error is $1-P$. These are idealized criteria. The action score is an analytical control. Published methods such as Fork-JEPA have different training procedures.

By the tower rule, $d_z^-=\mathbb E[d_z\mid I^-]$, so $X$ is the drop in the mean squared error for predicting a half difference when the reference is restored. For a fixed scalar outcome, $4X$ is the unscaled treatment-effect variable importance of [Hines, Diaz-Ordaz and Vansteelandt](https://arxiv.org/abs/2204.06030) applied to randomized plans and the reference covariates. We do not claim a new importance statistic. The proposal is to study **which future representation is selected when that statistic is optimized**.

A large $X$ need not imply decision value. For example, an expected cost gap taking two different strictly positive values has positive conditional variance but favors the same plan in both cases. The [Bayes calculation](review.md#what-changes-when-the-primary-score-is-average-regret) distinguishes these quantities.

## 3. A noisy physical combination with no one-edge shortcut

There are two body signs $B_0,B_1$ and two environment signs $E_0,E_1$, independent and uniform on $\{-1,1\}$. Define $K_{ij}=B_i E_j$. Three edge signs $K_{10},K_{01},K_{00}$ are independent fair signs and the missing one satisfies

$$
K_{11}=K_{10}K_{01}K_{00}.
$$

Each source edge $e$ supplies $L_e=K_e D_e$, where the independent sign errors $D_e$ have known means $\rho_e$ in $(0,1]$ and are independent of the physical factors. Define

$$
H=L_{10}L_{01}L_{00},\qquad \rho=\rho_{10}\rho_{01}\rho_{00}.
$$

Every assignment of the three source signs has exactly two assignments of the four factors. Bayes' rule on each independent noisy bit therefore gives $\mathbb E[K_{11}\mid L_{10},L_{01},L_{00}]=\rho H$. Removing any one bit leaves conditional mean zero. The observation model is a stylized combination of polarities. It is not a law of foot contact.

The full record also contains two independent fair cues $T,S$, independent of the edge process. $T$ is always visible. $S$ belongs only to the reference session, so $I=(L_{10},L_{01},L_{00},T,S)$ and $I^-=(L_{10},L_{01},T)$.

The future observation $O^c=(Y,U,V)$ has three channels.

- $Y\in\{-1,0,1\}$ describes motion. Its nonzero event has probability $1/2+s_c\delta K_{11}$, with $0<\delta<1/2$. When nonzero the sign is fresh and fair. The cost is $Y^2$.
- $U$ is a sign indicating the command, with conditional mean $s_c\lambda T$.
- $V$ is a sign indicating session context, with conditional mean $\kappa S$.

Take $0<\lambda,\kappa<1$. Generate the three channels with independent fresh noise conditional on the physical sign, cues and plan. Given $I,c$ they are still independent, since only $Y$ uses $K_{11}$. At decision time the learner sees only the source evidence, never a response from the target pair.

### Observable decision value

The true expected cost gap is $2\delta K_{11}$. Given full evidence its conditional mean is $2\delta\rho H$. The best plan uses the sign of $H$, has error probability $(1-\rho)/2$ and mean regret $\delta(1-\rho)$ relative to the informed oracle. Removing the reference gives regret $\delta$. Its value is therefore **exactly $\delta\rho$**. With imperfect source signs, both choices can remain possible in the worst case even though the average decision improves.

A direct predictor of the signed displacement mean always sees zero for both plans. A direct predictor of the **second moment** or the elementary product of signs makes the optimal decision. This control is essential to the interpretation.

## 4. Which feature survives compression?

Write $F=2Y^2-1$ and $r=2\delta\rho$. Then

$$
\mathbb E[F\mid I,c]=s_c r H,\qquad
\mathbb E[U\mid I,c]=s_c\lambda T,\qquad
\mathbb E[V\mid I,c]=\kappa S.
$$

**Proposition.** Among all centered unit-variance scalar functions $z(Y,U,V)$, the four optimal scores are as follows. An entry specifies the maximum and a corresponding target up to sign. Equalities of competing entries allow mixtures, so claims about unique selection use strict inequalities.

| Objective | Maximum | Winning candidate features |
| --- | --- | --- |
| $P$ | $\max(r^2,\lambda^2,\kappa^2)$ | $F,U,V$ |
| $A$ | $\max(r^2,\lambda^2)$ | $F,U$ |
| $R$ | $\max(r^2,\kappa^2)$ | $F,V$ |
| $X$ | $\max(r^2,\lambda^2\kappa^2)$ | $F,UV$ |

**Proof.** Under the pooled distribution $Y,U,V$ are independent, $Y$ has mass $1/2$ at zero and $1/4$ at each sign, and $U,V$ are fair. This follows by averaging over the independent hidden sign and cues. A complete orthonormal basis consists of the products of one element each from $\{1,F,\sqrt{2}Y\}$, $\{1,U\}$ and $\{1,V\}$. Centering removes the constant. Any term containing $Y$ linearly has zero conditional expectation by sign symmetry. The remaining seven products have the following conditional means.

| Feature | Full prediction | Kept by $A$ | Kept by $R$ | Kept by $X$ |
| --- | --- | --- | --- | --- |
| $F$ | $s_c r H$ | yes | yes | yes |
| $U$ | $s_c\lambda T$ | yes | no | no |
| $V$ | $\kappa S$ | no | yes | no |
| $FU$ | $r\lambda HT$ | no | yes | no |
| $FV$ | $s_c r\kappa HS$ | yes | yes | yes |
| $UV$ | $s_c\lambda\kappa TS$ | yes | yes | yes |
| $FUV$ | $r\lambda\kappa HTS$ | no | yes | no |

The action difference keeps terms odd in $s_c$. Removing the reference averages over the independent fair signs $H,S$ conditional on $I^-$. Subtraction keeps precisely the terms containing at least one of them. The surviving sign products are orthogonal under every criterion. Consequently each score of a unit-variance code is a weighted average of the squared coefficients in the table, with missing terms assigned zero. Products of factors strictly between zero and one cannot exceed their factors. The four maxima follow. $\square$

## 5. A success region and a failure region

Assume the decision rule receives only the two optimal scalar predictions, their plan identities and a fixed readout calibrated on separate training groups. It may not read source histories, network residuals or hidden states. The target $F$ allows a linear readout of physical cost. Predictions of $U,V,UV$ depend only on cues independent of $K_{11}$. They yield mean regret $\delta$ even with a perfect decoder.

**Separation.** In the nonempty interval

$$
\lambda\kappa < r < \min(\lambda,\kappa),
$$

only $X$ selects the useful feature among the four criteria. Its regret is $\delta(1-\rho)$ and the other three incur $\delta$. The difference $\delta\rho$ equals the entire value of the reference in this model.

**Failure.** When $r<\lambda\kappa$, the same criterion selects the product $UV$. Combining the command indicator and the session cue produces an apparently informative action difference specific to the reference. It is useless for the physical cost. This is a counterexample to any general claim that reference-dependent action differences identify useful physics.

**Prediction with an extra term.** For $\gamma\ge0$, maximizing $P+\gamma X$ uniquely selects $F$ up to sign precisely when

$$
r>\lambda\kappa
\quad\text{and}\quad
(1+\gamma)r^2>\max(\lambda^2,\kappa^2).
$$

This follows by adding the diagonal scores feature by feature. No finite nonnegative coefficient can overcome the product distractor when $r<\lambda\kappa$. A predictor using the reference and the action, but restricted to additive functions of the three output channels, cannot form $UV$. Reporting that restriction would be crucial.

### What would invalidate a strong interpretation?

- The result is about **objectives under one scalar prediction channel**. A scalar without a predictive objective or a precision constraint need not lose information. A wide model can carry several features, and a bypass can solve the decision directly.
- A supervised second-moment regressor has the same Bayes risk as the successful code. The comparison establishes no unconditional JEPA advantage.
- The proof optimizes a population target over all standardized functions with exact conditional predictors. Moving targets, stop gradients and finite samples do not automatically optimize this criterion.
- In this finite family the parity law is known to the analyst. Physical sources need not compose this way. Prediction of a measurable reversal, including a failure, in domains with different dynamics is the substantive open question.

### Why each history must be removed separately

Define $X_e$ by hiding the entire history of source edge $e$ and applying the same contrast criterion. For standardized $z$, let $b_f$ be its coefficient on basis function $f$. In this example removing either outer edge erases $H$ but leaves both nuisance cues visible. Orthogonality gives

$$
X_{10}=X_{01}=r^2(b_F^2+\kappa^2 b_{FV}^2),\qquad
X_{00}=X_{10}+\lambda^2\kappa^2 b_{UV}^2 .
$$

Consequently $\min_e X_e$ selects $F$ up to sign whenever $r>0$. Here a single outer deletion already achieves the same optimum. The gain comes from how the nuisance is distributed across histories. This is a reason to compare the three deletions separately before proposing another loss.

**Counterexample to a universal fix.** Replace the session cue $S$ by the product of three independent fair markers, one on each edge. Now removing any edge hides both $H$ and $S$. The three scores all equal the previous $X$, and the product distractor wins again if $\lambda\kappa>r$. In physical systems with genuinely redundant histories, a minimum over edges can also discard useful information. Treat deletion as a diagnostic.

## 6. What a fair test would require later

For fixed $z$ and paired training futures, let $G=(z(O^a)-z(O^b))/2$. Fit nested regressions for $\mathbb E[G\mid I^-]$ and $\mathbb E[G\mid I]$ on training groups. Their squared-error difference on separate groups estimates $X$ to the extent that both regressions approach the corresponding conditional means. With imperfect regressors it equals $X$ plus the coarse regressor's excess error minus the full regressor's excess error in expectation. A poor coarse predictor can counterfeit a gain.

Use cross-fitting by independent physical group, a matched coarse model and a final untouched assessment set. The learner must not be rewarded for deliberately damaging the reduced predictor. A first assessment can rank a frozen bank of candidate features with matched data and capacity. Optimizing an encoder and estimating a selected score on the same held-out groups would bias the assessment.

For a real sensor test, distinguish an action-linked cue from a session cue present only on the reference edge. Their interaction is a required negative control. Record the quality of the physical decision, including direction reversals, alongside all proxy scores. The [prospective protocol](evaluation.md#7-review-gates-before-training) specifies when to stop.

## 7. Check the algebra

Run `python research/check_identities.py` from the repository root with Python 3 and SymPy (checked with 1.14.0). The [symbolic check](check_identities.py) derives conditional means directly from the finite probability law, checks orthogonality and the diagonal coefficients of the four scores, and checks the outer deletion. It uses no sampled observations. The choice of physical assumptions and their relevance to robot data still require scientific scrutiny.
