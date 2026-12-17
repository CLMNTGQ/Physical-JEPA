# Which errors can a better forecast fix?

[Manuscript](../paper/decoder-transfer.tex) · [Study design](mechanical-protocol.md) · [Finite proof checks](../experiments/certificate.py) · [Simulation intervention](../experiments/substitute.py)

This analysis was conceived **after** the primary results. It uses the simulator at evaluation time and is excluded from all policy rankings. Its purpose is to separate the information encoded in the target, the quality of the predictor and the adequacy of the cost decoder.

## A bound for the actual learned target

Let $F$ be any centered unit-norm physical feature under a pooled future distribution $\mu$. For an embedding span, let $f$ be the orthogonal projection of $F$ onto the span, and write $\alpha=\|f\|^2$. The population linear readout of the feature uses exactly these projection coefficients. For each record $i$ suppose the two conditional future distributions have square-integrable densities with respect to $\mu$. Let $H_i$ orient their contrast so that

$$
L_i=\frac{H_i}{2}\left(\frac{dP_{i,A}}{d\mu}-\frac{dP_{i,B}}{d\mu}\right),
\qquad r_i=\langle L_i,F\rangle>0.
$$

This assumes that the sign of the physical feature contrast determines the optimal plan. Use exact conditional means of the fitted target as forecasts. The resulting signed gap satisfies

$$
\langle L_i,f\rangle
\ge r_i\alpha-\sqrt{(\|L_i\|^2-r_i^2)\alpha(1-\alpha)}.
$$

Indeed $f=\alpha F+u$ with $u$ orthogonal to $F$ and $\|u\|^2=\alpha(1-\alpha)$. Split $L_i=r_iF+v$ in the same way and apply Cauchy–Schwarz. The lower bound is attained for the span of $\sqrt{\alpha}F-\sqrt{1-\alpha}\,v/\|v\|$ if $v$ is nonzero. The adverse direction can depend on the chosen record. For any record with $\alpha>1-r_i^2/\|L_i\|^2$ the gap is strictly positive. A lower projection can still suffice. A forecast error larger than the residual margin can reverse the decision.

In our [finite law](replication.md), $F=2Y^2-1$, $H_i$ is the product of observed signs and $r_i=r=1/2$. Exactly one of $F,U$ is present in any nonzero odd-parity contrast. Squaring its coefficient contributes either $r^2$ or $s^2$. Each possible session factor contributes a multiplier $1+s^2$ after summing over inclusion. Therefore $\|L_i\|^2=(r^2+s^2)(1+s^2)^2=3.472666$. The uniform sufficient projection threshold is $1611333/1736333$, about 0.928009. This is a threshold on the **squared projection of a fitted target**. The different 0.863799 threshold concerns **retention of a nuisance sign at a population optimum**.

## Intervention in the finite law

We replay all 120 replicated-objective fits and check the original measurements before computing $m_c(i)=\mathbb E[z(O_c)\mid i]$. Replace the predictor by $m_c$ without changing the target or its linear readout. Each width has eight retention settings and five matched initializations. The counts pool different settings and repeated seeds. They describe the grid and carry no sampling interpretation.

| Width | Fits above sufficient threshold | Fits missing Bayes regret | Still missing it with exact forecasts |
| --- | ---: | ---: | ---: |
| 1 | 11 / 40 | 29 | 29 |
| 2 | 18 / 40 | 23 | 22 |
| 8 | 40 / 40 | 6 | 0 |

All fits above the sufficient threshold attain the Bayes action on every record after substitution. The width-eight failures establish that the trained forecasts can be responsible even when the target contains enough information. At width one, replacing the forecasts alone did not rescue a failed decision rule. An alternative decoder might behave differently. See [all fitted margins](../results/certificate.csv).

## Intervention in the two simulators

We condition on the complete physical support and markers of the simulator. The latent mean is available by evaluating the frozen target encoder on the deterministic future trace at all eight sign outcomes. For each of three future indicators, the sign error probability is 0.05. We integrate with the product probabilities, using the original training normalization. This operation sees the simulated future and uses the generating law. It is an oracle diagnosis. It does not estimate an exact conditional distribution under sensor quantization or unknown dynamics.

For the fixed affine cost decoder use $p_\lambda=(1-\lambda)p+\lambda m$. Excess squared latent prediction risk is multiplied by $(1-\lambda)^2$. If the two decoded cost gaps at the endpoints have opposite signs, the preferred plan changes at

$$
\lambda_*=\frac{|\widehat d_p|}{|\widehat d_p|+|\widehat d_m|}.
$$

With strict preferences and ignoring exact ties, the change in mean regret equals the average absolute true cost gap on newly wrong decisions, counting all other cases as zero, minus the same quantity on repaired decisions. The reduction in latent error has no sign constraint on this difference.

| Replicated model | Learned | Halfway | Conditional mean | Conditional mean and refitted affine decoder |
| --- | ---: | ---: | ---: | ---: |
| Grasp | 0.061743 | 0.054185 | 0.052517 | 0.052517 |
| Stance | 0.027663 | 0.037424 | 0.039872 | 0.034588 |

All five fits in each task agree on the endpoint direction. In stance, four of five affine slopes change sign under refitting on the 128 readout groups. The refitted endpoint also costs more than the original in every stance fit. In grasp the signs all persist. A scalar affine map can only preserve or reverse the ordering of two distinct forecasts, apart from a zero slope. Reporting only a fixed readout would miss this sensitivity.

[Endpoint results and simple prediction control](../results/substitution.csv) · [All 21 weights](../results/interpolation.csv)

## Independent test still required

The two tasks have the same favorable composition structure. The result may depend on the scalar bottleneck, the training recipe or the affine head. A meaningful extension would lock a fresh observation process, an independently designed mechanical task, a goal revealed after training and a range of decoder capacities. Compare with a cost predictor and a trace predictor using declared label and output budgets. Keep all four original partitions as retrospective data. An observation of the same effect on a new model and task is needed before promoting this as a general diagnostic.
