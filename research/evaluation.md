# How the proposal could fail

[Overview](../README.md) · [Problem](problem.md) · [Theory](theory.md) · [Method](method.md) · [Prior work](related-work.md)

**Prospective design.** This document specifies questions and interpretation before model training. Preregistration is pending. Physical ranges, sample sizes, feature scales, confidence level and smallest meaningful effect remain open until the measurement process is specified.

**Reading order after review.** Start with the [go/no-go criteria](#7-review-gates-before-training). The [mathematical audit](review.md) narrows H3 to finite resources and a declared prediction interface. The hypotheses here are prospective. No decision to run the physical study follows from the proofs.

## 1. Claims in order of dependence

| Claim | Decisive comparison | Evidence against the claim |
| --- | --- | --- |
| H1. Intermediate motion supplies transferable information in the chosen physical domains. | Complete source traces versus endpoint summaries, with a matched pre-action observation and menu. | The endpoint or initial-view model already recovers the first choice. No meaningful gain from temporal data. |
| H2. The reference changes some optimal decisions and its explicit use improves reuse. | First compare with and without the reference. Then compare explicit reference processing with a pooled model that sees the same three histories and equality relations. | The advantage disappears with matched capacity or persists after breaking reference correspondences where theory predicts they are necessary. |
| H3. Joint-embedding prediction helps at a declared label, capacity and compute budget. | Identical reference mechanism trained to predict observed traces, outcome features or action differences. Include analytic and Bayesian alternatives. | A direct or simple physical predictor is practically equivalent under a prespecified equivalence test or performs better. |
| H4. The model recognizes when transfer is unreliable. | At equal decision coverage, compare regret and confident mistakes against calibrated baselines. | Higher confidence on unidentifiable cases, worse selective regret, or improvements entirely explained by rejecting more queries. |

H1 can hold while H2 and H3 fail. The exact example establishes that the separation is possible. Its prevalence is unknown. A confidence interval too wide to distinguish relevant effects leaves a claim unresolved. Failure to establish superiority does not establish equivalence.

## 2. A staged study, if pursued

| Domain | Body factor | Environment factor | First commitment and observable outcome |
| --- | --- | --- | --- |
| Analytic control | Actuator gain | Transmission gain | Select one of two commands. Compare with the exact slider observer and the impossibility bound. |
| Simulated manipulation | Gripper response or pad compliance | Object mechanics | Choose between two fixed grasp-and-transport sequences. Score displacement error and slip measured during the trace. |
| Simulated locomotion | Payload or actuator response | Floor compliance or traction | Choose between two multi-stride command profiles at a common horizon. Score progress error and trunk motion, with a prespecified failure cost. |
| Optional MicroDuck validation | Logged configuration | Recognizable floor condition | Predict before replaying the first recorded motion. Use inertial, joint and independently measured motion where available. |

The slider is a logic check. The main simulators should have dynamics independent of that analytic construction. Both simulated domains need genuine mechanisms that can interact. The intended study uses ordinary sensor streams as inputs. Privileged simulator state is reserved for causal controls and scoring.

A single hardware log reveals only the outcome of the executed command. Offline replay can check its prediction. A credible real-world regret comparison requires repeatable matched starts, assignments covering both plans and explicit uncertainty over physical resets. Without those, limit the hardware claim to prediction. MicroDuck is optional.

## 3. Evaluation unit and leakage barriers

1. **Split before processing.** Create independent groups of bodies, surfaces, episodes and random seeds. Allocate groups to training, model selection, calibration and locked test. Node identities do not recur across these groups. Within a test group, both factors of a query appear separately in its permitted support histories. This is familiarity through supplied evidence, independent of weight fitting.
2. **Remove the full pair.** Reserve the query pair across all starts, views, actions and timestamps. Exclude its transitions from support, pretraining, normalization, hyperparameter selection, early stopping and online updates. Retain only the permitted initial observation as input. Use a single reserved pair per primary group or keep all reserved pairs out of every query's support.
3. **Control shortcut information.** Randomize local labels, file order, texture, recording length and episode order independently of dynamics. Match collection policies and source action coverage. Audit missing values, timestamps, state resets, camera cues and controller state. Compare a static-view baseline on matched and natural observations.
4. **Hold the candidate set fixed.** Specify the menu, horizon, task weights and success/failure features before test. Reuse the same predicted futures for multiple goals. Reserve new goals and action profiles as distinct stress tests so that transfer across pairs can be measured on its own.
5. **Lock decisions before scoring.** Save predicted traces, action contrasts, confidence and choices for the entire query group. Fork the simulator only in the evaluator. Run both plans from the same starts with paired disturbances where meaningful. Never return one branch as memory for another. Couple disturbances only when the pairing is physically justified.

## 4. Controls that could win

| Control | Explanation it tests |
| --- | --- |
| Initial observation alone, most recent episode, endpoints only | A simple cue or recency suffices. |
| Additive gap rule, rank-one gain estimator where applicable, low-rank completion | The comparison reduces to elementary interpolation. Give these methods declared access to matching source outcomes. |
| Explicit system identification and Bayesian inference over body, surface and interaction terms | Physical parameter inference with uncertainty explains the gain. Document the assumptions and any privileged model knowledge. |
| Full-history attention, contextual recurrent world model, pooled-memory JEPA | Generic contextual modeling or more memory suffices. |
| Reference memory with direct sensor, feature and action-contrast losses | The reference structure alone accounts for the benefit. |
| Oracle with true mechanisms or target transitions | Quantifies headroom with extra information. Exclude this row from fair rankings. |

Use the same histories, relation information, paired labels where relevant, action budget, readout access and tuning budget. Report parameters, training and inference compute, latency and memory separately. Report adaptations of published methods by the actual changes made.

Cross memory type (pooled or reference-based) with training target (joint embedding or direct physical prediction). Compare both within-memory loss effects and within-loss memory effects. A positive interaction is a separate claim requiring a paired difference of differences.

Test the [optional separation loss](method.md#5-a-testable-consequence-for-the-encoder) as a distinct supervised extension. On held-out matched cases, report physical regret both without corruption and at prespecified perturbation budgets. Audit pairs with incompatible preferences that remain within twice the corruption radius. Use the same normalized bottleneck for all comparisons and report the fraction of cases where the training objective is applicable.

## 5. Stress tests with interpretable outcomes

- Replace a body history while keeping a shared anchor and a surface fixed. Do the symmetric replacement for a surface. Construct valid alternative worlds and compare the predicted change **to the true change**. A response to an arbitrary shuffle alone is insufficient.
- Remove each of the three histories separately. Compare the three losses of information, their minimum and a preselected deletion of an outer history. Contrast a session cue confined to the reference with one distributed across all three histories, as in the [counterexample](reference-information.md#why-each-history-must-be-removed-separately). Include cases where known alternative paths make an edge redundant. Scramble correspondences while preserving marginal histories as a distinct check.
- Include target-only interactions with exactly identical source evidence and initial readings but reversed preferred plans. Use Lemma 1 to audit claimed performance. On balanced indistinguishable pairs inspect decision frequencies and report worst-case and average risk separately.
- Compare smooth regimes, contact thresholds and saturation. Vary source action coverage separately from sensor noise. Report harm from memory relative to the no-history model on the same queries.

## 6. Primary analysis and stopping rule

For each method, average regret over the fixed queries within an independent physical group. Average groups equally within each domain. Report domains separately. Avoid pooling incompatible physical units. Compare the candidate against the strongest prespecified comparator chosen on development groups, and publish the full control table.

The primary paired effect is mean group regret of the comparator minus that of the proposed method. Positive values favor the proposal. Estimate uncertainty by resampling independent physical groups and training seeds with the same resampled indices for competing methods. Preserve crossing of seeds and groups. Account separately for finite paired rollout uncertainty. Do not treat frames or repeated goals as independent experiments.

The evaluator should estimate **expected** plan costs before taking their minimum. Taking the best noisy rollout creates optimism. Paired method differences cancel the common oracle cost. Report uncertainty of the absolute oracle regret as well. Secondary outcomes include regret at matched coverage, wrong-sign costs, memory-induced harm, physical readout error and latency.

Before opening test data, freeze the practical effect threshold in each domain, use development-only variance information for precision planning, and document multiplicity handling for confirmatory comparisons. Require an effect beyond that margin with uncertainty accounted for in both domains for a broad claim. A win in one domain supports a narrower statement. If direct predictors explain the result, drop the JEPA-specific claim. If the task is solved from the initial observation, retire it as evidence for memory.

## 7. Review gates before training

**Gate A — Is there information worth transferring?** Construct paired cases that preserve the outer two source histories and the pre-action observation while changing the reference and the target response coherently. Use a documented symmetry or derive a valid physical intervention. Mere file swaps do not establish this. The [slider L/R pair](problem.md#does-the-reference-change-a-plan) is the minimal analytical check. A practical task needs a credible mechanism in its own physics. If the finer information only makes a fixed preference more confident, do not claim first-choice value.

**Gate B — Is the distinction observable?** For each proposed domain declare the sensor event, two plans, independent group, start distribution and matched tolerance. Identify which part of the full history or of the sensor stream is lost at each stage. If matching cannot be exact, provide a bound on how unmatched inputs could change costs or label the result as predictive association. A trained baseline missing the reference does not measure the oracle value of information by itself.

**Gate C — Can the new explanation lose?** Keep the same frozen feature bank, data and readout bandwidth across the four [selection criteria](reference-information.md#2-four-population-objectives-with-one-interface). Prespecify the following reversals for the finite model. They are mathematical predictions under its assumptions.

| Condition | Prediction to check | What a mismatch would mean |
| --- | --- | --- |
| The useful signal exceeds both distractors | Ordinary prediction selects the useful feature. | Check normalization, coverage, ties or optimization before comparing algorithms. |
| The useful signal is weaker than each distractor but stronger than their product | Only the combined criterion selects the useful feature among the four scalar objectives. | Inspect readout leaks, conditional fits and whether all candidate features were present. |
| The product of distractor strengths exceeds the useful signal | The combined criterion selects a spurious interaction. | Check whether the encoder is allowed to form products and whether the cues are independent. |
| Any one source sign is entirely unreliable | The shared physical sign carries no decision value. | Look for a side channel or a wrong prior. |

In physical domains vary the strength of the source measurements and the nuisance channels independently. A visible indicator driven by the plan and an unrelated session marker predicted from the reference are examples. Include both indicators together. Keep the underlying physical trajectories fixed for sensor-only interventions. The analytic thresholds apply to the stated finite law only. A wider predictor, a direct distributional predictor and a regressor of nonlinear physical moments are essential controls.

**Gate D — Is any benefit specific to joint embedding?** Compare a frozen feature bank with selection by $P,A,R,X$, a learned encoder, a direct outcome regressor, a direct action contrast and an analytical observer. Keep the physical labels, pairing, number of output scalars, readout access and fitting budget explicit. The first comparison tests information selection. An advantage in that comparison alone supports no claim about neural training.

For a separate low-label claim, pretrain all eligible models on identical histories and action traces, freeze them, then disclose a new observable outside the span of the old readouts. Match the available labels for each observable and report the label–regret curve. A new weighting of the same physical features belongs to the original test. Direct raw-trajectory models must also receive the full pretraining data.

**Decision rule.** If the reference has no plausible role in reversing a preference, stop the proposed physical task. If the effect disappears under matched information budgets, drop the architecture claim. Advance a general world-model claim only if the resulting prediction holds beyond the algebraic example and independently of a convenient choice of nuisance.
