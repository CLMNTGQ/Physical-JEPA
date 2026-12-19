# P1b · When an informative contact stops transferring

19 December 2026 · [Standing question](direction-a.md) · [Prospective protocol](https://github.com/CLMNTGQ/Physical-JEPA/blob/c5a6aa05b7331a3c0701fab788e548fedeabe9b1/research/contact-protocol.md) · [Research note](../paper/contact.tex) · [Reproduction](../experiments/contact/README.md) · [All tables](../results/contact)

**Decision. Close P1b on this synthetic contact law. Do not start P2 on it.** The contact transient is informative in the designed intermediate population. A simple model with the mechanics and one coefficient fitted to prediction targets leaves an excess over the conditional lower bound of 1.05% of the original ambiguity scale. The previous JEPA reacts to the evidence but is less accurate than the physical control on raw and latent futures. No advantage for a new learned memory has been demonstrated.

## 1. A fixed input distribution with different answers

The [earlier construction](action-results.md) gave two candidate futures for an unobserved body–surface pair. A and C are respectively the shared and separate starting references. Here each is measured laterally once. Both potential target gains are retained. The position traces measure the consequences of an imposed drive that rises linearly until a force cap is reached at 0.16 or 0.36 s. The two references swap the early and late order. An arbitrary sign determines which reference has the larger plateau. Order and amplitude are distinct.

Let $H$ be the earlier reference and $R$ the one whose plateau transfers. Each is uniform over A and C. The evaluator assigns probability $q/2$ to each of the two cases with $H=R$ and $(1-q)/2$ to each of the other two. Thus
$P(X)=\tfrac12 P(X\mid H=A)+\tfrac12 P(X\mid H=C)$ is the same at every $q$. The marginal law of the future is fixed as well. Only their association changes. At independence, the entire observed input has the same distribution for either target, including histories, local tags, timestamps, commands and noise.

For each family we simulated the two contact orders and both possible futures. At a fixed order, switching the unobserved target changes no predictor input. At a fixed target, switching the order changes only two of the 18 measured responses. We verified equality of the [independently reconstructed inputs](../results/contact/inputs.csv) at independence, no target transition, and invariance to renaming and route order. All comparisons use the same noise by slot, initial state, goals and eight original oblique actions. The goal enters only after prediction.

**Important scope restriction.** The probability of transfer is a controlled intervention, not an observed regularity of materials. This is a prescribed elastic ramp with saturation and an imposed association. It does not show that early slip predicts traction transfer on a real platform. The minimum separation of the two noiseless histories is about 19.7 sensor standard deviations in joint Euclidean distance. The uncertainty comes mainly from transfer, with little ambiguity in the measured order.

## 2. Within-population results

We used one training set of 2,048 families for each of three seeds, sampled outcomes at three associations, and 1,024 separate development families. The three learned comparators were refitted at each association with 900 updates apiece, giving 27 networks. A single contact order and transfer were sampled per training family. The four evaluation cells are averaged before averaging over physical families. The same development families serve all comparisons and cannot be reused for confirmation.

[Primary comparison](../results/contact/summary.csv) at $q=.75$ with noise. Smaller is better for the first four quantities. The final column is the average predicted mass assigned to C, measured by closeness of raw forecast draws to the two target alternatives when C reaches its plateau first. The nominal frequency is .75.

| Predictor | Raw MSE × 10⁶ | Latent MSE × 10³ | Joint energy | Regret × 10⁶ | C mass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal weights on the two physical estimates | 203.40 | 38.14 | .1180 | 82.37 | .500 |
| Physical inversion and calibrated residual | 153.20 | 28.72 | .0953 | 61.20 | .749 |
| Previous disagreement JEPA | 285.66 | 54.17 | .1790 | 151.26 | .572 |
| Previous raw trajectory variant | 223.88 | 41.90 | .1537 | 100.19 | .609 |
| Direct probabilistic network | 318.97 | 59.54 | .1914 | 156.63 | .569 |

The residual estimator assumes the drag law and candidate yield times. It learns a single slope from realized trajectories on other training families, without the identity of the transferring reference. It reduces raw MSE by **24.68%** versus the same two forecasts with equal mass, and regret by **25.69%**. The gain is positive for [all three training seeds](../results/contact/fits.csv). The JEPA uses the previous fixed raw readout. Its native embedding score and the joint score also trail the residual control. Model capacities and prior knowledge differ. We cannot infer a general ranking of JEPA and trajectory predictors.

### Stopping rule

Let $D$ denote the squared distance between the two possible futures divided by four and by the coordinate count. With no information about the true transfer this is the conditional MSE floor given both alternatives. Its mean is $201.4564\times10^{-6}$ for raw futures and $0.0377725$ in frozen latent coordinates. At .75 an oracle given the family, templates and transfer law has a [raw floor](../results/contact/bounds.csv) of $151.0923\times10^{-6}$. The observed physical excess is $2.1064\times10^{-6}$. Using this privileged bound gives an upper limit to possible improvement, even if a predictor used the remaining information perfectly.

| Prespecified pilot check | Observation | Decision |
| --- | --- | --- |
| Paired cue gain above .05 of mean $D$, positive lower descriptive limit in both spaces | Raw .24920 [.24874, .24967]. Latent .24921 [.24874, .24967]. | Cue useful |
| At independence, residual weights from an independent-population fit within .05 RMS of half | .01381 pooled, .02158 worst fit | Meets the neutral control |
| Upper descriptive limit of mechanical excess below .05 of mean $D$ in both spaces | Raw .01108. Latent .01109. | Stop before P2 |

The [descriptive intervals](../results/contact/effects.csv) condition on three fits, using 1,024 paired physical families. Percentages relative to equal weighting and differences divided by the collision floor have different denominators. A small remaining MSE does not bound improvements in all distributional scores. After [halving the integration step](../results/contact/sensitivity.csv) and leaving the estimator unchanged, the corresponding noisy excess fractions are .01211 raw and .01155 latent. At the two endpoints, the residual estimator fitted in the matching population gives 1.0104 and .01367 times the raw collision scale.

## 3. Blind change of transfer law

With the .75 fit frozen at evaluation, the residual estimator retains about .749 mass on C when C reaches the plateau first. When the association disappears the correct mass becomes .5. The same predictor that reduced raw MSE by 24.68% now **increases it by 24.81%** compared with equal weighting. A new fit trained under independence meets the neutral criterion. A blind predictor cannot infer a new association from these histories. The two checks answer different questions.

In the [secondary paired contrasts](../results/contact/shift.csv), removing the association raises raw MSE of the frozen previous JEPA from $285.66$ to $313.50$ in units of $10^{-6}$, an increase of 9.74%. The paired difference is .13816 [.13234, .14398] of the raw collision scale. This is evidence that its forecasts respond to the relationship. Its absolute score remains worse than equal weights. The paired breakdown for each comparator was added after the initial tables, without changing any fit, target or decision.

### Additional theoretical consequence

For two populations sharing the same observation law and possibly different conditional means $m_0(X)$ and $m_1(X)$, let $\mathcal R_i$ be expected squared loss per coordinate. Conditional expectation is an orthogonal projection. It follows that

$$
\mathcal R_0(m_1)-\mathcal R_0(m_0)
=\mathcal R_1(m_0)-\mathcal R_1(m_1)
=\mathbb E\|m_1-m_0\|^2/k .
$$

This equality holds for the respective population-optimal predictions. The empirical gains and penalties of fitted controls need not match exactly. For a common predictor $f$ that does not know which of these populations it faces, write $m=(m_0+m_1)/2$. The average of its two excess risks equals

$$
\mathbb E\|f-m\|^2/k+\mathbb E\|m_1-m_0\|^2/(4k).
$$

The maximum is at least this average. Choosing the midpoint attains equal excess in both populations and proves the sharp minimax value when both functions are known. With perfectly observed order and alternatives in the .50 and .75 example, this is $0.0625\,\mathbb E D$. The numerical value is conditional on that observation set. For raw histories alone the corresponding means must be rederived. This elementary extension after the pilot is not a priority claim.

## 4. Audit, limits and next test

A second run in another directory on the same machine reproduced all 27 weight files and eight CSVs byte for byte. The independent computation in [audit.py](../experiments/contact/audit.py) checked 90 raw and projected losses, explicit energy-score sums, and the original frozen projection and decoder. Scalar integration agreed with the two-dimensional solver within $10^{-15}$ per checked coordinate. Gaussian quadrature agreed within $5.6\times10^{-14}$ on the check grid. The protocol, implementation, fit-level table and negative comparisons remain available. This is reproducibility on the same stack, not external replication.

**Current scientific scope.** The calculable limit and calibration failure motivate a paper about evidence in world models. Further work must distinguish it from contact calibration and domain shift in [prior work](contact-protocol.md). No improvement over an existing JEPA family, external code replication, hardware validation or conference readiness is claimed.

**Next discriminating test for a paper on evaluation.** Derive a partial-information transfer problem from a second mechanical law without drawing a transfer label. For example, a preloaded spring can engage a second stiffness beyond a threshold, and the same contact preload can govern both past and future dynamics. First check whether the prior motion provides an observable, imperfect indication of engagement. Require identical budgets, strong physical controls, and new held-out families. Stop if transfer is determined by a single threshold lookup or if ambiguity is unrelated to the observable histories. Do not optimize the current platform architecture further.
