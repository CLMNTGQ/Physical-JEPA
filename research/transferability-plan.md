# How much independent physical evidence does a JEPA remember?

17 December 2026 · [Direction A](direction-a.md) · [Research directive](../AGENTS.md) · [Previous results](../README.md#what-the-current-study-establishes)

**Planning decision.** Test whether a world model can tell how much a past interaction should change its forecasts for an unseen body–environment pair. The first deliverable is an analytical check and a simulator pilot without neural training. This is a proposal. No new evaluation has been run or locked.

The [seven-history comparisons](../results/composition/test_comparisons.csv) did not establish a matrix advantage. Several predictors passed the [evidence relocation check](relocation.md). Both worlds allowed exact composition. The next experiment changes the physical interactions and the evidence available about them. Keep the two simulators, candidate actions, known relations between histories and first-decision constraint. Freeze all weights and normalization before evaluation. No transition, calibration or probe on the target pair is allowed.

## 1. Compare two memories at the same cost

A loaded robot has never moved on foam. One route to a prediction uses three records. The loaded robot moved on tile, an empty robot moved on tile, and that empty robot moved on foam. A second route could use wood and a different reference load. Both routes lead to exactly the same query.

| Six records available | Information to isolate |
| --- | --- |
| Repeat the first route with fresh measurements | Sensor noise can average out. A physical interaction specific to a pair persists across repetitions. |
| Use two routes with distinct intermediate loads and surfaces | Independent pair effects can also average out. The routes still share the target endpoints. |
| Share one of the three pairs across routes and remeasure it | A test of partial redundancy. Reserve this pattern for evaluation. |
| Copy the first three records exactly | A control for spurious certainty from counting duplicates. |

Pair the conditions by target family, initial observation, commands, goals and true query futures. Balance the choice of reference route. Give every model the same observations, timestamps, commands and local equality relations. Shuffle names and record order while preserving the relations. Do not expose the intervention, reliability, simulator parameters or a condition label.

## 2. Establish what can be learned before training

**Scalar check.** Let $Q$ be a shared response with Gaussian prior variance $v$. Each of two route estimates is $X_i=Q+U_i+N_i$. The two persistent route errors each have variance $s^2$ and correlation $\rho$. The two measurement errors are independent with variance $n^2$. The query is $Y=Q+T$, where $T$ is an independent target-specific effect of variance $t^2$. Assume centered jointly Gaussian variables with all other latent covariances zero and fixed known variances.

For two freshly measured routes the proposed reference calculation is

$$
c_\rho=\frac{(1+\rho)s^2+n^2}{2},\qquad
\operatorname{Var}(Y\mid X_1,X_2)=t^2+\frac{v c_\rho}{v+c_\rho}.
$$

With repeated pairs $\rho=1$. With independent route errors $\rho=0$. Measurement noise alone makes the two designs equivalent in this check. Persistent route effects favor independent evidence. The target-only variance remains. Exact copies require conditioning on a single measurement. Verify these statements by direct conditioning and simulation. This reference sees route estimates and known variances. It does not give a performance bound for raw nonlinear sensor traces.

**Physical pilot.** First use the spring. Add a persistent, pair-specific offset to log stiffness-to-mass ratio. Then use a persistent pair-specific rotation on the platform. Vary effect size independently of fresh sensor noise. Include the original separable case, a partly informative case, and matched worlds differing only by an invisible target perturbation. Use physically valid parameter ranges and record any clipping. Construct two equally likely worlds with identical inputs by changing only the sign of a target effect. The predictor must assign the same distribution in both worlds. Evaluate against the equal mixture conditional on the fixed base family. This diagnostic gives the reference extra information about the base physics. Assess calibration across families using predictions from the permitted histories only.

**Stop before fitting** if the target leaks, if the proposed observable loses the physical effect, or if a simple estimator already saturates a valid same-information bound in the physical pilot. Quantify whether any predeclared goals change their best action. Keep the physical forecast question separate if they do not. Publish the pilot curves and the reason to proceed or stop.

## 3. Test one change to the world model

Learn a distribution over latent physical responses from histories on other pairs. Encode repeated records of a pair together, then combine evidence using the relations across pairs. Sample one response per hypothetical world and reuse it across the eight candidate actions. Use the query futures from training families only as prediction targets in a common frozen sensor embedding. Keep costs and physical parameters out of representation learning.

**Strongest simpler explanation.** A probabilistic predictor of the full sensor trajectories with the same relations and a simple correction for repeated observations may suffice. Include it alongside learned recursion, a pooled probabilistic JEPA, and a physical estimator with explicit noise and pair effects. Disclose the physical estimator's equation knowledge. Match storage, training examples, parameter and compute budgets for learned models. Report any mismatch.

**Discriminating check.** For each family compare the predicted spread of action differences with and without repeated pairs. Across fresh families compare that change with the change in realized squared prediction error of the predictive mean, using the same coordinates. Repeat with the physical interaction switched off and noise unchanged. A model that always trusts diverse observations more can fail this check. Reserve the equality prediction for the scalar case. Estimate the direction and size of the physical effect separately in each simulator.

Remove the grouping operation while retaining the same input tags and model capacity. Also test a predictor using only counts for uncertainty and a control that resamples the latent independently per action. A gain explained by record counts, the readout or simulator knowledge cannot establish the proposed memory mechanism.

## 4. Freeze the test and decide

1. **Development.** Fit on paths of length three. Use separate families to choose the strongest comparator per domain and endpoint. Set practical margins for each score and for physical cost, an equivalence tolerance for invisible effects and sample sizes from pilot variability. Publish a dated protocol with fixed seeds, family generators, frozen metrics, multiplicity correction and failure rules before generating test families.
2. **Confirmation.** Use two seven-pair paths with partial overlap as the primary challenge. Include five-pair paths and all other overlap conditions as diagnostics. At each length keep the number of records equal across conditions. Use independent training populations, multiple initializations and fresh physical families. Keep all conditions, goals and actions of a family paired in inference. Report simultaneous intervals accounting for training populations and families.
3. **Primary outcome.** For each family stack the differences between the eight action futures and the first action as reference, omitting the zero contrast. Use a shared, frozen sensor encoder fitted on training data. Encode each future before differencing and standardize with training statistics. Score the joint distribution of the seven contrasts with the [energy score](https://doi.org/10.1007/s10479-022-04611-9), using equal sampling budgets. Also report absolute future errors, calibration and interval widths by degree of overlap. Check exact future embeddings against raw sensor goals before attributing failures to memory.
4. **Decision check.** After freezing forecasts, reveal new goals. Select the first plan by minimizing predicted expected physical cost with a common training-only readout. Retain the trajectory predictor's direct choice as a separate control. Report excess cost relative to the best plan given the same evidence where computable. Report full-information regret separately. A difference in joint uncertainty alone need not improve a single action choice.

| Evidence | Decision |
| --- | --- |
| Adjusted lower bounds clear the locked forecast margins in both domains for informative and partially ambiguous histories, and the grouping ablation loses the gain | Replicate independently. Claim improved decisions only if the corresponding physical cost criterion also passes. |
| A target effect is invisible | Require calibration within the locked tolerance and no fictitious benefit from copies. Never require guessing the hidden sign. |
| A simple control ties, only a decoder improves, or one domain fails | Retain the strongest control. Report the scope or limit. End this architecture comparison without tuning on test families. |

## 5. Check the contribution before scaling

[LeMémoire](https://arxiv.org/abs/2611.38780) conditions a JEPA on transitions in its current world. [OneWorld](https://arxiv.org/abs/2609.30946) already shares a physical mechanism across actions. [One Touch, Two Futures](https://arxiv.org/abs/2612.11970) studies the calibration of updates after contact. These are preprints. The proposed distinction is learning how **overlap among histories on other pairs** should affect predictive uncertainty before any local interaction. Check the full methods and competing work again before claiming novelty. The scalar calculation alone is a sanity check.

Only after independent replication, compare a public visual world model under the same evidence constraints. Consider MicroDuck if the relevant effects exceed sensor resolution. Review question, novelty, rigor, empirical strength, clarity and reproducibility separately against the project's 4/5 target. Preserve all negative outcomes and seek external review before a submission decision.
