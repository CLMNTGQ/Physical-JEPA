# The memory contains a contact signal. Does weighting by it help?

21 December 2026 · [Design before the simulations](https://github.com/CLMNTGQ/Physical-JEPA/blob/f87cd2db6f7144c28863b7759c117e6d10c53edc/research/reliability-design.md) · [Manuscript, section 9](../paper/main.pdf) · [All tables](../results/reliability) · [Reproduction](../experiments/reliability/README.md)

**Decision. Close this weighting mechanism at development.** Relative to the older disagreement JEPA, the new predictor reduces trajectory MSE by 25.8%. But a matched predictor that weights paths using just the commands reaches slightly lower error and energy. The measurement-dependent weighting does not explain the improvement. Keep the question of selective uncertainty open. This pilot neither confirms a new architecture nor licenses a hardware claim.

## 1. What the model could know

Each family supplies two versions of the same prediction problem. The target body and support have never interacted. Three paths of three observed pairs each link them. Each pair supplies two reset traces of 16 time samples. The second command on the middle edge of path A is 3.15 N. In the reflected version, we change the two internal settings on that path while leaving the target body and support alone. This changes the three gaps along A. The target futures, 18 commands, offsets, noise and path order remain the same. The predictor receives a single version. It has no access to the other version, clean records, true settings, test-time gradients or target-pair transitions.

**Extension of the [two-spring construction](preload-theory.md).** For displacement from equilibrium in units of 10 mm, the input is $bu$, the gap is $g=s(T_j-P_i)$, and the time constant is $\tau$. Here $s=100/k$, $b=sa$, $\tau=c/k$. The unknown stiffness $k$, damping $c$ and actuator gain $a$ are shared by all pairs in a family. Each edge has its own constant sensor bias. For the 0.55 N step let $y_1,y_2,y_3$ be the first three noiseless observations, including bias. No admissible setting reaches contact on this step. Hence

$$
r=\frac{y_3-y_2}{y_2-y_1},\qquad \tau=-\frac{1}{16\log r},\qquad
b=\frac{y_2-y_1}{0.55\,r(1-r)}.
$$

Subtract $0.55b(1-r)$ from each edge's first observation to recover its offset. Apply the earlier monotone endpoint inverse on active records, and a lower bound equal to free travel on inactive ones. The old box constraints become $s\le sP_i\le3s$ and $4s\le sT_j\le6s$, with

$$
\max(100/110,100\tau/40,b/1.04)\le s\le
\min(100/90,100\tau/30,b/0.96).
$$

All constraints are linear in the eight scaled settings and $s$. Conversely any feasible assignment supplies a compatible world by division by $s$ and recovery of $(k,c,a)=(100,100\tau,b)/s$. Thus two linear programs give **attainable** missing-gap extrema. Monotonicity transfers them to futures. This calculation uses clean observations and belongs solely to the evaluator. In noisy histories, identification and expected error can differ substantially.

**Feasibility before neural fitting.** In [256 new families](../results/reliability/feasibility.csv), the 6.2 N response is determined for 0 weak and 256 strong histories at matched engagement counts. The 0.85 N query is always determined. At fixed intermediate commands, 234 pairs differ in identification. The simulator replayed both extremal worlds within $2\times10^{-13}$ mm on this sample. A numerical ODE solution differed by at most $8.1\times10^{-8}$ mm across 64 target trajectories. Centering cancels a constant offset shared by both records. This is a designed invariance and gives no evidence about changing bias.

## 2. Forecasts at fixed commands

The candidate encodes each edge in 16 numbers, maps the three ordered codes to a 24-dimensional path vector $h_p$ and learns a positive score $v_e(u)$ per edge and action. The action head receives

$$
\lambda_p(u)=\left(\sum_{e\in p} v_e(u)\right)^{-1},\qquad
m(u)=\left(\frac{\sum_p\lambda_p(u)h_p}{\sum_p\lambda_p(u)},\ \log\sum_p\lambda_p(u)\right).
$$

The variance interpretation is an inductive bias. No label forces a score to be a variance. A shared four-dimensional Gaussian draw drives all eight predictions in the frozen two-dimensional target space per action. The command control retains all sensor measurements in $h_p$. Only the network producing $v_e$ is blinded to traces. The no-query control removes the candidate action from this network alone.

**Prospective development comparison.** Five independent training populations, one initialization each. We average within each of 1,024 families across the two intermediate histories. Lower energy is better for the 14 embedded action contrasts. Raw MSE averages all eight trajectories, in mm². The point estimate uses the known equations and no training labels. Its degenerate distribution is included for context. [Fits](../results/reliability/fits.csv) · [Means](../results/reliability/scores.csv) · [Paired changes](../results/reliability/effects.csv)

| Predictor | Parameters | Energy | Raw MSE | 6.2 N MSE | Coverage | Width (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sensor gate | 20,515 | 0.3291 | 1.905 | 5.593 | 90.00% | 10.02 |
| Command gate | 20,515 | 0.3277 | 1.867 | 5.508 | 89.85% | 10.02 |
| No query at gate | 20,515 | 0.3347 | 1.906 | 5.596 | 89.90% | 10.06 |
| Disagreement JEPA | 7,503 | 0.3687 | 2.567 | 7.353 | 90.67% | 11.49 |
| Direct pooled prediction | 140,000 | 0.3295 | 1.894 | 5.588 | 89.93% | 9.79 |
| Conditional neural process | 21,492 | 0.4386 | 2.576 | 7.746 | 89.16% | 11.87 |
| Sensor gate exchanged between twins | Same fit | 0.3533 | 2.266 | 6.651 | 89.87% | 10.85 |
| Mechanical fit | Point | 0.3343 | 1.355 | 3.936 | — | — |

- **Primary development criterion fails.** Command minus sensor energy is −0.00139 with descriptive 95% limits [−0.00757, 0.00739]. Relative gain is −0.42% against a requirement of +5%. The candidate improves in 1/5 fits, below the required 4/5. The physical estimator has lower trajectory error in every fit. A direct predictor is also competitive. The candidate is larger than the earlier JEPA and changes the path representation and prediction head together.
- **Exchange.** Substituting only the twin's path scores raises energy by 0.02429 [−0.00061, 0.05754]. This meets the mean-direction check. Its interval includes zero. A perturbation to a trained predictor can hurt even when a model trained without the perturbed signal matches it.
- **Width criterion fails.** In 946 pairs exactly one clean history determines the 6.2 N forecast. Going from ambiguous to resolved, the sensor gate's mean width falls from 10.32 to 9.71 mm, a 5.87% contraction against 10% required. Coverage is 89.43% and 90.19%, within the specified range. High-force MSE falls from 6.06 to 5.18 mm². Its absolute gain is 0.88 [−0.32, 2.15] mm². The command gate narrows by 5.02%. The direction alone cannot distinguish the mechanisms.
- **Calibration and uncertainty.** Use a separate 1,024-family calibration sample per layout, shared across models. A fit-specific scale from the original intermediate layout applies to both twins. The exchange diagnostic uses its own calibration. No clean label enters calibration. The 5,000 crossed bootstrap replicates resample whole fits and paired families independently, conditional on calibration. Five fits give poor resolution of training variation. Secondary limits are unadjusted. No independent confirmation sample was opened.

## 3. Exploratory diagnostic after the comparison

Does the state contain any usable indication of whether a history constrains the response? Freeze every model. Fit linear ridge probes with a fixed penalty of 0.001 on standardized features of 1,024 separate simulations (seed 912260). **Only the probes receive clean identification labels.** Compute single-history ROC AUC on the original intermediate histories of the already exposed development panel. Separately measure how often the diagnostic ranks the resolved history higher in the 946 discordant pairs, splitting ties evenly. [Every probe](../results/reliability/probe_fits.csv) · [Averages](../results/reliability/probes.csv)

| Signal in the sensor-gated model | Single-history AUC | Correct paired order |
| --- | ---: | ---: |
| Commands and path order | 0.489 | 50.0% |
| Records on unchanged paths | 0.478 | 50.0% |
| Middle trace of A | 0.908 | 100.0% |
| Encoding of this trace | 0.884 | 100.0% |
| Representation of A | 0.862 | 93.2% |
| Pooled representation at 6.2 N | 0.890 | 94.9% |
| Weight assigned to A | 0.722 | 87.6% |
| Negative exact terminal standard deviation | 0.628 | 76.2% |
| Negative 32-draw standard deviation | 0.589 | 74.5% |

The final two rows use the spread directly. The first of those two removes Monte Carlo noise analytically using the linear decoder and Gaussian loading. Both are different measurements from a supervised probe. Identical noise makes the paired ordering much easier than judging one history. The known position of A helps the local probes. Single-history AUC for the command control's pooled representation is 0.886. A signal in the memory is consistent with both architectures. This diagnostic establishes neither causal use nor a calibration defect. Even a well-calibrated predictor of noisy futures might poorly classify noiseless identification.

**Next discriminating test.** On new development families vary independently whether contact occurs and how close it is to first engagement. Use repeated noisy observations of the same physical family to separate structural ambiguity from sensitivity to measurement error. Compare the frozen spread with actual conditional squared error, alongside a noise-aware mechanical reference. If poor discrimination of clean identification accompanies accurate prediction of noisy risk, retire that discrimination target as a test of uncertainty. If a repeatable selective error remains, establish that it is predictable from public histories before changing the loss. Keep the first-action information boundary and all earlier tests intact.
