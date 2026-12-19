# P1c and P1d · What a past contact can tell a world model

19 December 2026 · [Protocol fixed before simulation](https://github.com/CLMNTGQ/Physical-JEPA/blob/e4ef8363a759ae3764faab9a2d7dc2afa6c2d1e7/research/preload-lock.md) · [Derivations](preload-theory.md) · [Technical note](../paper/preload.tex) · [Reproduction](../experiments/preload/README.md) · [Tables](../results/preload)

**Decision. Advance the theory and evaluation paper within direction A. Keep P2 closed.** A matched intervention changes what can be known about the first action on an unseen physical pair. An existing joint-embedding predictor benefits but leaves much of that information unused. A single physical route already works well when it is informative. A larger unconstrained neural network is more accurate than the JEPA in this setting but has worse coverage. These results give no evidence of a superior learned mechanism.

## 1. What changed after P1b

The [contact study](contact-results.md) varied an imposed association between early contact and the later response. Here four independent body preloads and four independent support settings determine all movements. There is no sampled transfer probability. The load sets the distance to the second spring. A sensor sees movement from the loaded equilibrium, hiding that equilibrium. A sufficiently large command reveals the distance, while a weak command only says the second spring lay farther away.

For example, a body has been tested on support 1. Body 1 has been tested on both support 1 and the new support. If all three movements engage their second springs, the three gaps add with alternating signs to give the missing gap $T_0-P_0$. An extra contact elsewhere can leave this quantity completely ambiguous. Some target actions remain predictable in either case.

The comparison uses four matched layouts of 18 previous step commands, none on the target pair, with the same physical family, local labels, time samples, noise by slot, future trajectories and goal. In each weak–strong pair we exchange 0.8 and 6.2 N on the middle edges of A and B. The number of engaged pairs is identical in **all 1,024 families**, averaging 5.515 of nine. The intermediate arm exchanges a different pair of commands. The placebo moves the strong force between two incomplete routes. Counts are matched by design only for weak versus strong.

## 2. Identification in the absence of noise

| History | Mean gap width (N) | Identified at 0.85 N | At 3.15 N | At 6.2 N | Mean minimax MSE (mm²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weak | 1.689 | 1,024 | 176 | 0 | 8.420 |
| Intermediate | 0.666 | 1,024 | 594 | 495 | 2.804 |
| Strong | 0 | 1,024 | 1,024 | 1,024 | 0 |
| Placebo | 1.697 | 1,024 | 176 | 0 | 8.526 |

[All actions](../results/preload/actions.csv) · [Extremal witnesses](../results/preload/structure.csv). Identification means every physical setting compatible with the complete clean history gives the same sampled trajectory. For the strongest query the weak arm permits a mean terminal range of 12.66 mm. It permits exactly zero range at 0.85 N. A model reporting a single binary confidence value for the entire history would miss that distinction.

The final column averages a per-history worst case under the boxes and exact history. It is not a population error floor. The strong case has zero structural ambiguity under perfect readings, while sensor noise still makes its prediction uncertain. See [the proof](preload-theory.md) for the distinction and the conditions under which graph connectivity alone is sufficient.

## 3. Noisy simulation and decision criteria

Each earlier movement has 16 measurements with independent 0.8 mm Gaussian noise. We score prediction of the **clean** 8 × 16 target positions. Numbers are raw position MSE in mm². The final column is the paired weak minus strong change, with a descriptive 95% normal interval across the 1,024 matched families conditional on the fitted models.

| Predictor | Weak | Intermediate | Strong | Placebo | Paired improvement |
| --- | ---: | ---: | ---: | ---: | --- |
| Population prior | 7.271 | 7.271 | 7.271 | 7.271 | 0 |
| Single physical route | 8.489 | 3.678 | 0.044 | 8.077 | 8.445 [7.744, 9.146] |
| Physical posterior | 1.714 | 0.870 | 0.042 | 1.700 | 1.672 [1.520, 1.825] |
| Disagreement JEPA | 2.460 | 1.887 | 1.575 | 2.532 | 0.885 [0.714, 1.055] |
| Raw trajectory variant | 2.437 | 1.960 | 1.575 | 2.524 | 0.862 [0.682, 1.042] |
| Direct pooled network | 2.395 | 1.630 | 0.298 | 2.470 | 2.097 [1.901, 2.292] |

[Individual fits](../results/preload/fits.csv) · [All scores](../results/preload/scores.csv) · [Paired changes](../results/preload/effects.csv) · [Grid sensitivity](../results/preload/quadrature.csv).

**The physical criteria pass.** The posterior MSE decreases by 97.55%, above the fixed 10% margin. The placebo gain is 0.85%, an absolute 0.0146 mm² with limits [−0.0558, 0.0849], comfortably below half the strong gain. The intermediate gain is 49.25%. Increasing quadrature resolution changes mean MSE by at most 0.047% across layouts, below 2%. Exact identification at the two extreme forces and a heterogeneous intermediate group match the protocol. This is a development result without selection-adjusted inference or independent confirmation.

**The learned comparison stays negative.** With the same histories the JEPA improves by 35.96%, the raw sibling by 35.36% and the pooled model by 87.54%. The three strong-arm JEPA fits range from 1.516 to 1.633 mm², compared with 0.191 to 0.504 for the larger network. Neither their capacity nor their heads are matched. The results compare complete predictors and cannot assign the gap to a particular loss, path reduction or representation. The single-route rule is unreliable in weak layouts, even worse than the prior there. Its strong performance when all three links are informative removes the case for a new architecture on this law alone.

### How the comparisons work

- **Physical controls.** The posterior knows the noiseless response function, independent generating prior and Gaussian variance. The unconditional control uses the prior implied by the training distribution. Given $P_0,T_0$, the three route likelihoods separate. On a uniform midpoint grid, if $A,B,C$ are the edge likelihood matrices indexed by body and support, integrating the two internal settings gives $AB^\top C$ up to a common factor. Multiply across routes, normalize, and aggregate by $T_0-P_0$. The main grid uses 48 points per setting and the refinement uses 96. This is a numerical estimate of the Bayes predictor under the given law. The single route maximizes the weakest edge's log likelihood gain over free motion. It combines three fitted gaps with alternating signs, using a truncated-prior fallback for weak evidence. The threshold is a heuristic.
- **Learned controls.** We refit earlier controls for three routes and explicit force magnitudes. No comparator sees the latent settings or clean engagement labels. The open-spring response gives a common residual input. Each predictor uses one random layout per training family, 4,096 families for each of three seeds, 1,500 AdamW updates, four samples per training example and 32 joint action forecasts at evaluation. The JEPA uses a four-number route representation, mean aggregation and a disagreement-dependent scale. The raw variant shares the reduction and predicts positions without the adaptive gate. The pooled control maps each concatenated ordered path to a 96-dimensional vector and averages the vectors. Their parameter counts are respectively 7,503, 8,140 and 140,000. A separate set of 4,096 families supplies the common predictive projection, two coordinates per action, and a fixed ridge decoder. Training permits same-pair examples in those independent families. Every evaluated pair is unseen at prediction time. No test-time fitting is allowed.
- **Scoring.** We average the losses over fits within each evaluation family. The latent energy score uses the seven differences relative to action zero, scaled by the square root of the 14 coordinates. It uses exact grid probabilities or the off-diagonal sample estimate. Regret is the extra squared terminal error relative to choosing the best of eight true actions for a goal drawn uniformly from 14 to 40 mm. The predictor receives no goal before forecasting. The interval is the 5th to 95th percentile of the terminal value at 6.2 N. Finite-sample quantiles and discrete grid quantiles differ.

| Strong history | Projected MSE | Contrast energy | Regret (mm²) | Coverage | Width (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Physical route | 0.0091 | 0.0745 | 0.0487 | Point | 0 |
| Posterior, 48 | 0.0085 | 0.0525 | 0.0430 | 87.01% | 1.36 |
| Posterior, 96 | 0.0085 | 0.0517 | 0.0441 | 89.16% | 1.39 |
| Disagreement JEPA | 0.2737 | 0.3094 | 1.8973 | 86.39% | 8.79 |
| Raw trajectory variant | 0.2806 | 0.3143 | 1.8310 | 87.14% | 8.97 |
| Direct pooled network | 0.0615 | 0.1459 | 0.2595 | 77.83% | 3.27 |

In weak versus strong histories the posterior interval shrinks from 8.84 to 1.36 mm. The JEPA changes from 8.92 to 8.79 mm. With **the intermediate commands fixed**, the [evaluator-only split](../results/preload/intermediate.csv) distinguishes 529 disconnected and 495 connected families. Posterior width changes from 7.90 to 2.66 mm, JEPA width from 8.84 to 9.26 mm. The latter is a diagnostic of poor adaptation of spread. The split is selected by physical state, so it is descriptive. Changes across layouts alone do not prove that the model reads engagement from the traces. None of these results establishes exact conditional calibration.

## 4. Limits and additional checks

**Prospective population witness.** In a separate constructed population, symmetric mechanical adjustments preserve the weak histories under either orientation in all 1,024 paired rows. The strongest target differs in all pairs while the set of target trajectories is unchanged. The fixed positive-link rule has raw MSE 0.145 in the original orientation and 7.189 after reversal. A symmetric mixture scores 1.795 and 1.785. The coupled lower bound on average risk across orientations is 1.778. Strong histories distinguish the paired settings in every case. The illustrative fixed rule still reads only C, so it ignores that new measurement. The construction uses 512 independent magnitudes and their negatives. It does not estimate how often such a reversal occurs. [Tables](../results/preload/shim.csv)

**Prospective local limit.** A physical change of size $\delta$ can have a first-order effect on a future and only a second-order effect on the last historical measurement. With a fixed time grid and independent Gaussian repeats of one unchanged world this gives a one-sided local $n^{-1/4}$ resolution for the adjustment, or $n^{-1/2}$ prediction MSE. Analytic distances over 12 depths give repetition ratios of 15.996 and 4.000 at the smallest halving for first and established contact. No repeat experiment or robot measurement is being reported. The inactive case stays indistinguishable. [Calculations](../results/preload/grazing.csv)

**Exploratory simultaneous bands.** After the primary run we inverted bands of ±3.004 mm for the 288 samples with a 5% family-wise error budget. The weak, intermediate, strong and placebo intervals include the true gap in 986, 985, 987 and 987 of 1,024 families respectively, counting 38, 39, 37 and 37 empty sets as misses. Mean high-force terminal width among nonempty sets decreases from 18.40 mm to 10.25 mm between weak and strong. The simultaneous construction is conservative under the specified noise law and differs from the marginal 90% posterior interval. [Bands](../results/preload/bands.csv)

**Exploratory readout check.** The exact targets passed through the frozen projection and decoder incur 0.00157 mm². Sending the refined physical mean through the same maps changes strong-arm MSE from 0.04198 to 0.04306. The JEPA forecast is 1.5405 mm² away from that mechanical mean in squared distance. Its large error does not require a large distortion from decoding an accurate latent prediction. This check uses the evaluator and retrains nothing. [Readout table](../results/preload/readout.csv)

## 5. Audit and stop

Independent ODE integration agrees to $1.20\times10^{-10}$ N. All 8,192 extremal linear programs agree with graph bounds to $4.45\times10^{-16}$ N. Simulating both clean endpoint assignments reproduces histories within $7.11\times10^{-15}$ N. Explicit summation over $4^8$ settings for a small grid in one family per layout matches the posterior within $1.12\times10^{-16}$ in probability. A second same-machine training and scoring run reproduced all nine model files and eleven tables byte for byte. This establishes computational repeatability on that stack.

**Publication decision.** Combine the prior observation-equivalent examples, P1b transfer reversal and P1c continuous preload mechanism around a testable question. Which action-conditioned futures are determined by the evidence a world model receives, and does it reduce uncertainty selectively when those futures become recoverable? Only the monotone difference class has the exact interval theorem. There is no claim to a generic JEPA improvement or to have established publication-level novelty.

**Next discriminating test.** Before another training campaign, freeze a blind evaluation with fresh mechanical families, variable unobserved stiffness, damping and actuator response, plus a matched external neural baseline. Keep the command layout fixed in one contrast while changing actual engagement, and include a sensor-offset control. Recompute the identification set under the expanded nuisance class before labeling any family resolved. If those settings make the intervention uninformative, bound the result to the original law. Otherwise check accuracy and interval contraction together at matched coverage on the held-out worlds. Reserve the test set until implementation and all thresholds are frozen. No P2 or MicroDuck deployment is justified by this pilot.
