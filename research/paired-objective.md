# A paired loss for a predictive embedding

[Overview](../README.md) · [Width theorem](capacity.md) · [Decision bounds](decision-bounds.md) · [Reference code](paired_objective.py)

**Question.** Can we optimize $P+\gamma X_\pi$ without rewarding an intentionally bad predictor that lacks one source? Yes, at the population level, with a precise sampling requirement. The target network must receive gradients from the new term. Nothing in the derivation establishes convergence of a moving-average teacher.

## 1. Sampling contract

Use training groups only. For each loss item pick an edge $e$ independently with distribution $\pi$. Write $B=I^{-e}$ for all remaining evidence, including the plan menu and the shared initial cues. Draw two full records $I_1,I_2$ **independently conditional on the same $B$**, each from the true conditional law. The records may coincide. They must come from coherent physical cases. Matching only by a similar image or replacing the reference file while leaving a physically inconsistent outcome breaks this requirement.

For both records and both plans obtain future observations $O^c_j$. Each must have the intended conditional law given its own record, even when conditioning on the partner record and the selected deletion. In particular

$$
\mathbb E[z(O^c_j)\mid I_1,I_2,e]=m_c(I_j),\qquad
m_c(I)=\mathbb E[z(O^c)\mid I].
$$

Paired disturbances between plans are allowed when these marginals hold. In a partially observed system, merely rerunning the noise at one fixed hidden state need not draw the correct companion world. A simulator can use exact conditional generation when the mechanism permits it. Otherwise the paired identity must be relinquished or its approximation error justified. The [nested conditional fits](reference-information.md#6-what-a-fair-test-would-require-later) remain a separate diagnostic.

**Exact construction in the finite family.** The three observed edge signs are independent fair signs under the prior. Given the retained record, independently redraw the omitted sign and its independent markers twice, leaving all retained cues unchanged. For each completed record draw a latent sign with conditional mean $\rho H$ and use that same latent sign for the two plan futures. Generate the motion and indicators under the [stated channel laws](capacity.md#1-information-and-predictions). The latent sign is used only to define outcomes. This integrates over hidden uncertainty consistent with each record. It does not justify resampling an arbitrary hidden variable in a contact simulator.

No sampled companion or future observation is used to score a new pair at inference. The two plans are evaluated against a single frozen record. The learner receives a plan specification, never the realized feedback sequence.

## 2. One predictor, one target representation

Let $z(O)\in\mathbb R^k$ be a trainable feature of an observed future window, centered with identity covariance under the pooled, balanced training law. The context encoder and action-conditioned predictor produce $p_c(I)$. Share the predictor between records and prevent either prediction from reading its partner. Define

$$
D_j=\frac{z(O^a_j)-z(O^b_j)}{2},\qquad
g_j=\frac{p_a(I_j)-p_b(I_j)}{2},\qquad
u=g_1-g_2,\qquad v=D_1-D_2.
$$

Use the same plan order for both records. For $\gamma\ge0$ use

$$
\boxed{
\ell=\frac14\sum_{j=1}^2\sum_{c\in\{a,b\}}
\|p_c(I_j)-z(O^c_j)\|^2
+\frac{\gamma}{2}\big(\|u\|^2-2u^\top v\big)
}.
$$

In practice the second term is computed as written. It equals $\gamma(\|u-v\|^2-\|v\|^2)/2$. The subtraction matters because $v$ depends on the learned target. Replacing it by a plain squared residual also penalizes variation in the targets. Detaching the target removes the gradient that selects the future feature in this derivation.

## 3. Population identity

For any record function $f$ let $C_e f=f-\mathbb E[f\mid I^{-e}]$. Let $d=(m_a-m_b)/2$ and $g=(p_a-p_b)/2$. Write $\|\cdot\|_{L^2}$ for the root mean squared Euclidean norm over the stated record law, and include a balanced plan draw in the prediction norm.

**Theorem 2.** Under the sampling contract and hard whitening, the exact population objective is

$$
\mathbb E\ell = k-P-\gamma X_\pi
+\|p-m\|_{L^2}^2
+\gamma\sum_e\pi_e\|C_e(g-d)\|_{L^2}^2.
$$

**Proof.** By conditional least squares, the base term is $k-P+\|p-m\|_{L^2}^2$. For conditional independent copies, expanding the inner product gives

$$
\frac12\mathbb E[(f(I_1)-f(I_2))^\top(h(I_1)-h(I_2))\mid e]
=\mathbb E[(C_e f)^\top C_e h].
$$

First condition on both records to replace $v$ by $d(I_1)-d(I_2)$ in the cross term. Apply the identity with $(g,g)$ and $(g,d)$. Completing the square gives $\|C_e(g-d)\|_{L^2}^2-\|C_e d\|_{L^2}^2$. Average over $e$. The subtracted term is $X_\pi$ by the tower rule. $\square$

For each fixed target, the unique population-optimal predictor up to null sets is $p=m$ when attainable. Both excess terms are nonnegative and the first already forces equality. The profiled loss is $k-P-\gamma X_\pi$. It is bounded below by $-\gamma k$ since $0\le X_\pi\le P\le k$. This is a population bound. A negative finite-batch loss can be legitimate.

If the achieved population loss is within $\epsilon$ of the unrestricted optimum under the same target class and law, both the representation score deficit and the mean squared predictor error are at most $\epsilon$. In the [decision bounds](decision-bounds.md) one may then take $D=\epsilon$ for the ideal operator and $\xi\le\sqrt{\epsilon}$ for the predictor. A training loss measured on a finite sample does not supply that premise.

## 4. What prevents a degenerate solution?

| Failure mode | Protection and limit |
| --- | --- |
| Constant target, duplicate dimensions or arbitrary rescaling | Enforce $E[z]=0$ and $E[zz^\top]=I_k$. Reject an insufficient-rank feature bank. The covariance condition alone says nothing about task relevance. |
| An intentionally bad reduced predictor | The objective uses only the deployed predictor evaluated on two valid contexts. The extra residual in Theorem 2 is nonnegative. |
| A constant predictor | For an attainable nonzero conditional mean, a constant predictor is suboptimal. If no predictable information exists, a zero prediction may be correct. Local optimization failures remain possible. |
| Learning a session shortcut | A product of nuisance signals can still win the spectral competition. The width theorem explicitly predicts this failure. |
| Reading the second record through batch statistics | Fit feature preprocessing on the training partition only. Do not mix contexts in the predictor or supply partner identifiers. Use independent examples for checking the population identity. |
| Near-duplicate or deliberately opposite references | Forcing the two records to differ changes their conditional distribution. Retain identical draws or use justified weights and an explicit alternative estimand. |

### Why matching matters

Suppose the two records have correct conditional marginals but are correlated given $B$. Even at $p=m$ the extra improvement for this deletion is then

$$
X_e-\mathbb E[(C_e d)(I_1)^\top(C_e d)(I_2)]
$$

instead of $X_e$, assuming the future marginal condition still holds. Copying one record makes the improvement vanish. Forcing opposites can exaggerate it. Report the sampling scheme as part of the method.

## 5. Executable reference formulation

The [NumPy implementation](paired_objective.py) uses a fixed feature bank of observed windows followed by a learned orthonormal projection. Let $x(O)$ be the train-fold whitened bank and $W^\top W=I_k$. Then $z=W^\top x$. Constant columns are dropped during whitening. The target is full rank under the fitted empirical law up to numerical precision. The population calculation requires population whitening. Distribution shift or misspecified features can break the match.

1. Fit the basis once on the pooled, equally weighted training outcomes. Reuse it for every item. The basis may include nonlinear functions of sensor windows but no identifiers, hidden simulator parameters or goal-specific labels.
2. Form arrays with axes **batch, matched record, candidate plan, channel**. The middle two axes have length two. A predictor supplies the forecast array with $k$ channels. The context network sees each record on its own.
3. Evaluate the joint loss. The reference returns derivatives with respect to the forecast array and the target projection. Pass the former through the predictor. The latter is projected onto the tangent space at $W$. Orthonormalize after a parameter update. The algebraic implementation contains no optimizer or data collection loop.
4. Fit any physical readout after freezing the predictive representation, on separate training groups. Inference uses only the single-record predictor and that readout. An alternative neural target encoder must enforce comparable whitening and allow the target gradient before invoking the profile argument.

The constrained linear head makes the anti-collapse condition explicit. The [baseline with a moving-average teacher](method.md#2-memory-and-prediction) and this joint objective are distinct algorithms. Comparisons must hold the training observations, transpose conventions, channel counts, paired access and optimization budget fixed.

## 6. Required audits

Use [the deterministic checks](check_capacity.py) to verify coefficients, loss gradients, rank rejection and the variance identity. They cannot establish that real records satisfy the conditional sampling law. Before training, document which hidden factors would be resampled and which are held fixed, verify conditional independence by construction or justify an alternative, and keep a direct conditional-moment competitor.
