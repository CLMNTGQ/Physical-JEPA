# Test specification for a distribution over physical responses

17 December 2026 · [Plan](transferability-plan.md) · [Pilot and scalar bound](evidence-pilot.md) · [Frozen comparisons](../experiments/evidence/inference.py)

**Before generating confirmation families.** The claim under test is that uncertainty which follows the identity of a physical pair and the disagreement of paths improves prediction on an untried combination. The strongest alternatives include direct trajectory prediction and inversion of the physical laws. An accurate mean or a gain from a cost readout alone is insufficient.

## Decisions made using development only

The [initial scores](../results/evidence/initial_dev_scores.csv) and [fits](../results/evidence/initial_dev_fits.csv) cover 40 neural fits. The first proposed model, `coupled`, uses a shared perturbation for persistent pair effects. Its predictive spread barely responds to switching the pair effect on. For instance, on disjoint spring paths its contrast variance is 0.1371 without the effect and 0.1361 with it. Squared errors are 0.02346 and 0.41262. The learned distribution misses a strong change in predictability.

Make one in-scope change. Compare nominal latent predictions obtained via the two paths. Their difference can reveal an unreliable composition before any new action. Pass a disagreement statistic and the fraction of pairs in common to a small network that scales the latent perturbations. Freeze `adaptive` as the candidate. Keep the original and a matched ablation which does not couple repeated physical perturbations.

For the secondary choice check, the training-only least-squares inverse on the spring has spectral norm above 1,000. It amplifies small departures from the target manifold. Use a fixed ridge penalty 0.01 on mean squared reconstruction in both domains for **all** methods, and keep direct trajectory choices where available. This change has no effect on primary scores. Retain the original development results. [Final development scores](../results/evidence/dev_scores.csv) · [Individual fits](../results/evidence/dev_fits.csv). The 40 initial fits are also present in the 64 final development fits.

## Evidence and budget

- Use the [simulators](../experiments/evidence/benchmark.py) and reference map of the pilot. Mix equal prior probabilities for zero and full effects in training. Sensor noise is always 0.035 times the training scale. Withhold the regime. The eight actions are fixed. The target starts at rest. Every query is evaluated before receiving its goal or consequences. Paths are given in canonical order by their relations, with randomized exchange and no persistent names. This is a supplied graph. We do not infer graph structure from sensory input.
- Fit on two three-pair paths with distinct intermediate nodes (45%), remeasured identical pairs (40%) or exact copies (15%). The new test has two seven-pair paths sharing only their first pair. It requires inference with partial overlap, unseen during fitting and model selection. Use identical base families, measurement errors, physical parameters and goals across effects and layouts where shared. Five-pair paths and other seven-pair layouts are diagnostics. Reference data are shared and fixed. Training a predictor never uses the target pair as an input.
- Fit [eight predictors](../experiments/evidence/evidence_net.py) on each of eight independently generated training populations per domain, two initializations each. Populations 0 and 1 belong to development. Use 2 through 9 for confirmation. Each contains 2,048 families. The 256 confirmation fits use 900 updates of 64 examples each, the same sampled indices and four draws per training example. The energy loss covers absolute futures and action contrasts with a small mean stabilizer. The candidate has 7,407 parameters, the controls 7,358–8,122. Learned predictors encode 12 values per record plus the supplied relations. Tensor operations and output sizes differ. Exact compute equality is not claimed.
- Use 384 development families and 1,024 new confirmation families per domain. The spring and platform seeds are 410000 and 410001 in development and 420000 and 420001 in confirmation. Pilot standard errors of the full-effect repeat versus distinct MSE difference were 0.0156 and 0.0219 at this size. This budget resolves pilot-scale effects. It is not a power guarantee for small architecture differences.

## Mechanism and controls

For record $h_e$ with supplied match bit, the encoder emits three four-vectors $m_e,b_e,c_e$. For path $p$ let $q_p$ be the matrix composition of its nominal vectors using the [previous operation](composition-lock.md). At length $L$ and shared fraction $r$, the bounded scale network uses

$$
d=\log(1+100\|q_1-q_2\|^2/L),\qquad
g=.05+2.95\,\sigma(\mathrm{MLP}(d,r)-.75).
$$

Sample $m_e+g(b_e U_e+c_e V_e)/4$, with independent standard normals by pair for $U$ and by measurement for $V$. Copies reuse both. These are learned sources of variation, with no identifiable physical labels. Compose each sampled path, average their response vectors and predict all actions from the same draw. No hidden effect size, parameter or goal is used to infer $g$.

| Name | Difference |
| --- | --- |
| `ungrouped` | Same adaptive network and tags. Draw independent pair errors on remeasurement. Exact copies still share errors. |
| `coupled`, `iid` | No disagreement scale. Shared and independent pair perturbations, respectively. |
| `raw_gate`, `trace` | Predict full sensor trajectories with or without the gate. Project with the same encoder for scoring. |
| `recursive`, `pooled` | Learned recursion with additive skip, or pooling with both endpoints. |
| `law`, `point`, `switch` | [Known equations](../experiments/evidence/physics.py). Approximate bootstrap over measurement and interaction errors, deterministic inversion, or choose the interaction scale by comparing squared path disagreement with four times estimated noise. The last retains the mixture prior on repeated paths. These controls receive additional knowledge of the laws. |
| `count` | Candidate mean plus sampled training residuals scaled by length and mixed by shared fraction. |
| `independent` | Independently permute the particle indices per action. Keep the candidate's empirical marginals fixed. |
| `exchange` | For diagnosis only, feed the scale network the opposite regime's matched records. Keep all other inputs, weights and draws fixed. Extra information is used only to corrupt this internal computation. |

## Fixed decisions

[Scoring code](../experiments/evidence/evidence_score.py) uses 20 draws and an unbiased pair-distance estimator of the energy score, divided by $\sqrt{14}$. Lower scores are better. Stack the seven two-feature differences relative to action one. Also report absolute latent error, squared error, variance, coordinate range, coverage, first-plan regret and sign twins. Goals are fresh trajectories drawn by the previous rule. Score regret as excess mean squared trajectory error against the best realized plan. The same-information Bayes regret for nonlinear histories is unknown.

**Primary.** For each domain and regime select the smallest development mean across repeated and distinct layouts from all stand-alone alternatives. Do not select among controls constructed from the candidate. Different references per regime are a demanding evaluation device. No predictor receives the regime. Require the lower simultaneous bound on $0.95 S_{\mathrm{ref}}-S_{\mathrm{adaptive}}$ above zero in all four cases. For the separate decision claim apply the same rule to regret, including direct choices in selection.

| Domain | Effect | Energy reference | Decision reference |
| --- | --- | --- | --- |
| Spring | Zero | point | point, direct |
| Spring | Full | trace | law, direct |
| Platform | Zero | point | point, direct |
| Platform | Full | coupled | pooled, common readout |

**Mechanism.** On the equal mixture of the two regimes require a 2% gain separately over `ungrouped`, `coupled`, `count` and `independent` to ascribe a meaningful gain to each corresponding design choice. A penalty from deliberately exchanging scale inputs is weaker evidence. For that diagnostic require a penalty over 0.005 on partial overlap, a partial-minus-repeated penalty over 0.005 and equivalence within ±0.003 on repeated paths. Also check a full-minus-zero increase above 0.03 in the repeat-minus-distinct contrast MSE for the candidate and for deterministic inversion. Report the latter two comparisons separately from architecture claims.

**Calibration.** Use the mean fraction of coordinates inside the sample range. For 20 independent draws an exchangeable continuous target has coverage $19/21$. Require equivalence within ±0.05 on the balanced mixture and on full-amplitude sign twins separately. The twin check stresses a different target distribution. Marginal coverage alone does not establish conditional calibration. Check exact duplication by comparing paths with the corresponding single draw reused. Never claim the invisible sign can be inferred.

**Inference.** Average the two paired fits per training population. Cross a bootstrap over eight independent populations with a bootstrap over the 1,024 independent physical families. Keep conditions, fits, goals and methods paired. Use 20,000 draws and two-sided Bonferroni percentile intervals over all 30 contrasts. Few training populations limit interval accuracy. Show the signs and every planned comparison. No architecture rescue on the test set. Failure of primary superiority ends the comparison and blocks a general architectural claim, independent replication for scaling, visual expansion and hardware deployment.
