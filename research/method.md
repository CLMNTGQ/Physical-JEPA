# Proposed model and learning signal

[Overview](../README.md) · [Problem](problem.md) · [Theory](theory.md) · [Evaluation](evaluation.md) · [Prior work](related-work.md)

**Status.** This is a specification for a candidate model. It has not been implemented or evaluated. The inductive bias is that a history about a body and a history about an environment become more useful when interpreted relative to a shared reference.

**Role after review.** This architecture is a reference implementation proposal for the [revised question](review.md). With enough width the two messages can relay the outer histories unchanged. Even a trained model that always uses the reference could be doing direct regression. Treat the learning objective, memory organization and decoder as distinct interventions.

## 1. Predict a missing physical episode

Make many small support graphs during training. In each, remove every episode of one body–environment pair from the context. Give the predictor only the remaining histories, their equality relations, the initial observation on the hidden pair and a candidate plan. Use the subsequent trace of the hidden pair only as a **training target**. Entire test groups, including their source episodes, are absent from fitting.

For example, the query is a loaded body on foam. One history records the loaded body on tile. A second records the unloaded body on foam. A third, the unloaded body on tile, connects them. The third history matters even though neither of its endpoints is the requested configuration or material. The [hard-stop construction](theory.md#4-a-slider-with-a-hard-stop) gives an explicit case where losing this reference makes a decision impossible.

## 2. Memory and prediction

Let $\psi$ denote network parameters, separate from the physical instance $\theta$. Use a shared temporal encoder of timestamped commands and measurements. Retain intermediate motion, with an explicit endpoint-only ablation. Pool episodes within an observed edge as an unordered collection while preserving time inside each episode.

$$
e_{rs}=\operatorname{Pool}_{h\in H_{rs}} T_\psi(h).
$$

For each reference path $p=(i,k,\ell,j)$ containing the three observed edges, form two context messages and one record.

$$
r_p=F_\psi(e_{ik},e_{\ell k}),\quad
s_p=G_\psi(e_{\ell j},e_{\ell k}),\quad
m=\operatorname{Pool}_{p}\Psi_\psi(r_p,s_p,e_{\ell k},o_0).
$$

The first message compares two configurations on one surface. The second compares two surfaces using one configuration. The common edge keeps the absolute reference available. The map $\Psi_\psi$ may model interactions. The two messages have operational roles, with no claim that their coordinates recover mass or compliance.

For the primary comparison use one preselected path per query. With several paths, use permutation-invariant pooling and report dependence on path overlap. A graph with no such path is a separate stress condition. A declared fallback uses the full set of tagged source histories with a missing-path indicator. It cannot inherit a path-based guarantee.

A **joint-embedding predictive architecture (JEPA)** maps both the context and the target observations to learned representations. The model predicts a sequence of embeddings of future sensor windows for each candidate $c$.

$$
\hat z^c_h=P_\psi(m,c,h),\qquad
z^c_h=E_{\bar\psi}(Y^c_{W_h}).
$$

$$
\mathcal L_{\mathrm{pred}}=\mathbb E\sum_h \omega_h
\|\hat z^c_h-\operatorname{sg}(z^c_h)\|_2^2.
$$

Here $W_h$ indexes early, middle and terminal windows, $\omega_h$ are fixed positive weights summing to one and $\operatorname{sg}$ stops gradients. The target encoder tracks the online observation encoder inside the temporal model by exponential moving average, following the [target-network precedent](related-work.md#nearby-world-models). It sees neither pair identifiers nor the support graph. Use an explicit anti-collapse term on the online embeddings, such as a per-coordinate standard-deviation floor and an off-diagonal covariance penalty. Report latent effective rank and sensitivity to the candidate action. A constant embedding is a failure even at low prediction loss.

The model receives the intended command sequence or controller specification. A future realized feedback command would leak the outcome. Both plans read the same frozen memory. Predictions never become new evidence.

## 3. From latent futures to a choice

Define $\phi$ on instrumented observations before training. Fit a shared linear readout $L$ on the training groups only, from the concatenated target-window embeddings to these physical features. Freeze it for evaluation. This step uses outcome supervision and is reported separately from representation learning. Use expectations of nonlinear features, for example mean squared displacement, rather than squaring a mean displacement.

$$
\hat\mu^c=L(\hat z^c),\qquad \hat d=\hat\mu^a-\hat\mu^b,\qquad
\hat a(w)=\arg\min_{c\in\{a,b\}} w^\top\hat\mu^c .
$$

Readout bias and prediction error are distinct. If $\|L\|_{\mathrm{op}}\le K$, the expected target embeddings are $\bar z^c$ and $\|L(\bar z^c)-\mu^c\|\le e_c$, then

$$
\|\hat d-d\|\le
K\sum_{c\in\{a,b\}}\|\hat z^c-\bar z^c\|+e_a+e_b .
$$

This follows by adding and subtracting the two decoded target means. The [decision bound](theory.md#3-what-a-goal-independent-record-must-preserve) connects this error to regret. Without a useful readout, a small latent loss alone gives no decision guarantee. The physical units and scales are shared across models.

## 4. Separate the potential sources of improvement

The baseline JEPA uses the masked-pair latent loss plus anti-collapse regularization. Fit the readout afterward. Two controlled changes identify what contributes.

- **Change the memory.** Keep the predictor and target loss. Replace the two reference comparisons by a single attention pool with the same edge information, tokens and relation tags.
- **Change the loss.** Keep the reference comparisons. Predict the physical features or the full observed trace directly. Also train a direct predictor of $\mu^a-\mu^b$ with the same paired training outcomes. These alternatives can succeed without reconstructing a JEPA representation.

A secondary variant can use paired rollouts to fit a readout jointly and penalize $\|\hat d-d\|^2$ on the training groups. It uses additional supervision. Compare it with the same paired supervision on every suitable control and keep its results separate. The geometric bound motivates reporting error in direction as well as magnitude. Blind normalization of near-zero effects can give noisy ties excessive weight.

## 5. A testable consequence for the encoder

Consider two training cases with the same plan menu, matched initial cues, and different latent mechanisms. Select cases with similar source endpoints when possible. Use paired outcomes on training groups to estimate their physical contrasts $u$ and $v$. Define

$$
\Gamma(u,v)=\min_{0\le t\le1}\|tu-(1-t)v\|_2.
$$

By [Proposition 2](theory.md#3-what-a-goal-independent-record-must-preserve), if $\Gamma$ exceeds an acceptable worst-case regret $\tau$, merging the two records would force excess regret for some unit-ball objective. With record corruption of radius $\rho$, a separation of at most $2\rho$ allows this collision at the midpoint. This necessity assumes a deterministic decision rule, the full objective ball, a fixed menu and no side channel around the record.

**Proposed auxiliary loss.** Normalize each complete goal-independent record to a unit vector $\tilde m$ before prediction and measure the perturbation radius in that space. Require a small positive margin $\zeta$ with $2\rho+\zeta<2$. Penalize costly confusions by

$$
\mathcal L_{\mathrm{sep}}=
\mathbb E\left[
[\widehat\Gamma-\tau]_+
[2\rho+\zeta-\|\tilde m_1-\tilde m_2\|_2]_+^2
\right].
$$

Select the coefficient of this auxiliary term and its margin settings on validation groups, then freeze them before testing. For restricted goals replace $\Gamma$ by the worst deterministic two-case regret computed from Lemma 1 over the allowed weights. Exclude cases that share exactly the same evidence yet differ through an unobserved target-only effect from this separation objective. They belong in the ambiguity test.

This is a proposed surrogate for a necessary condition. It cannot certify predictive accuracy. It requires action outcomes on training pairs and is sensitive to errors in the estimated contrasts. Compare with the same normalized architecture without this loss, a generic distance penalty on matched cases, a contrast predictor with identical labels, and the same penalty applied to direct models. If every model benefits similarly, the contribution concerns a learning signal shared across architectures.

## 6. What can be said about uncertainty?

For each case, compare the predicted gap to uncertainty in the **contrast**. A valid radius $q$ with $\|d-\hat d\|\le q$ implies the same sign whenever $|w^\top\hat d|>q\|w\|$. Missing this threshold means unresolved under that bound. The primary metric still scores every decision.

One possible empirical radius uses independent calibration groups. Take the maximum contrast-error norm over the fixed query set within each group. For $n$ exchangeable calibration groups use the order statistic at rank $\lceil(n+1)(1-\alpha)\rceil$, with infinity if the rank exceeds $n$. Symmetry of ranks gives marginal coverage for another exchangeable group, with conservative ties. Select the confidence level before scoring.

This statement requires the scored target itself to be observed. Calibration on a finite rollout average covers a comparable noisy average. To cover the underlying expected contrast one must also bound rollout estimation error. Distribution shifts, selected subgroups and conditional accuracy among accepted decisions require separate checks. Path agreement alone cannot establish reliability.

## 7. A capacity-matched alternative

The [new analysis](reference-information.md) motivates four comparisons that preserve the same prediction interface. They ask whether a candidate feature is predictable, sensitive to the command, informed by the reference, or useful for predicting how the reference changes a command effect. The last criterion is $X$. It requires both a full predictor and a predictor deprived of the shared history. The deployed predictor still receives all three histories.

Start conceptually with a fixed set of standardized scalar future observables derived without the task label. Include a nonlinear motion feature and combinations of nuisance channels. Select one feature using a training-only population-score estimate for each criterion. Evaluate the same frozen prediction and readout interface. This isolates feature choice from optimization. A larger representation and learned encoders are separate extensions.

For a new encoder objective, the population target $P+\gamma X$ is a hypothesis. A practicable estimator would need nested conditional fits on different groups and a check for bias from a weak predictor of the reduced context. A naive loss that rewards the two predictors for disagreeing can increase simply because one becomes worse. Keep that loss out of the primary comparison. The supervised separation penalty in section 5 tests a different idea.

For any claim about capacity, specify whether it limits the stored histories, the future representation or the numerical precision at the planner interface. The proof constrains a single standardized **future feature**. It does not impose a one-bit constraint on stored memory. Log the inputs to the readout and disallow shortcuts through the full context during that comparison.
