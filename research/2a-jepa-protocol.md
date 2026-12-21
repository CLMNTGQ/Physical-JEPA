# 2A · Genuine action-conditioned Physical-JEPA

**Prospective design note · 21 December 2026**  
Status: protocol proposal; no new families, training runs or results are claimed.  
Parent: [Direction A](direction-a.md) · [1A signed-effect audit](projection-audit.md) · [shared development plan](../nextstep.md)

## 1. Research question and falsifiable claim

Can a JEPA learn a reusable latent representation of physical response from separate body–surface interactions, then predict the action-conditioned future of a held-out body–environment combination without observing any transition from that combination?

The specific 2A hypothesis is that the current fixed PCA target basis discards part of the paired surface-response signal, while the current predictor further fails to recover the remaining signal. A learned target representation may preserve that signal better without sacrificing ordinary future prediction.

The claim is not that an encoder can reconstruct trajectories better. It is that a genuine joint-embedding predictive architecture can predict signed action-conditioned physical differences on unseen combinations more accurately than the current baseline and the strongest matched simple predictors, while retaining ordinary-trajectory fidelity.

**Strongest simpler explanation:** the paired signed effect is predictable from flattened histories by ridge or direct regression, and the apparent gain of a learned representation is due to a more favorable readout, target scaling, or capacity. 2A is falsified if the JEPA does not beat these controls on the preregistered paired effect metric, or if any gain comes with unacceptable degradation on ordinary futures.

## 2. Mandatory architecture: a real JEPA

The current experiments/microduck/train.py is a supervised latent/trajectory forecaster with a fixed PCA target transform. It does not implement a target encoder, an EMA target update, or a JEPA latent-prediction objective. It must remain a historical baseline and must not be described as the new JEPA.

Implement a separate model with these components:

1. **Context encoder** f_theta: encodes only the admissible sensor histories from the source body–surface pairs. Preserve path and record structure; use a permutation-aware aggregation only where the data-generating design warrants it. It must not receive target-pair observations, target material labels, privileged state, contact flags or evaluator identifiers.
2. **Target encoder** g_xi: encodes the future sensor segment for the training target pair into a latent target z_plus = g_xi(o_plus). It is used only to construct training targets. It is never called on the held-out query pair at inference.
3. **Action-conditioned predictor** q_phi: predicts zhat_plus_a = q_phi(c, a, h), conditioned on context representation c=f_theta(H), a feasible action a, and a declared prediction horizon h. The action catalogue and units are fixed before fitting.
4. **EMA target update**: update the target encoder only by xi <- tau xi + (1-tau) theta (with a separately documented parameter mapping if encoder heads differ). No gradient flows through g_xi. Log the EMA schedule and target-network parameter drift.
5. **Latent prediction objective**: train by a stop-gradient latent prediction loss between q_phi(f_theta(H),a,h) and g_xi(o_plus). Add only explicit anti-collapse regularization (variance/covariance or a justified alternative). Report each loss term separately. Do not substitute a PCA regression loss and call it JEPA.
6. **Physical evaluation readout**: fit any mapping from predicted latent to physical quantities using training data only, with identical capacity and data for every representation. Keep it outside the JEPA objective. Primary effect evaluation uses a preregistered readout and a matched readout-calibration budget. A readout cannot use query-pair labels or outcomes.

The target encoder's future segment may come from the target pair only in training examples belonging to training combinations. All validation/test combinations must be compositionally held out. At inference, the model receives source histories and a candidate action/horizon only. It receives zero transitions, probes, calibration or sensor packets from the queried body–surface combination.

## 3. Data split and leakage contract

- Preserve the existing 448-family bank as exposed development evidence only. Do not call it independent confirmation.
- Define new training, development and untouched confirmation family IDs before generating or opening new outcomes. Split by independent family/reset, never by individual trajectories.
- Hold out body–surface combinations from JEPA training. Test both a strict held-out combination and a held-out factor-combination regime if supported by the physical design. State precisely which body and surface factors were seen separately during training.
- Keep the paired worlds, target material identity, actual target futures, contacts, simulator state and all query labels in evaluator-only storage.
- Build every input tensor from the admissible source histories. Add automated tests that replace or permute all query-pair data and verify bitwise-identical model inputs and forecasts.
- Fit normalizers, target encoder, readout, action scaling and any hyperparameters on the allowed training/development partitions only. Confirmation data remain unopened until the model, comparator and analysis are frozen.

## 4. Controlled comparison

Train and score under matched data access, action catalogue, horizons, optimization budget, family splits and repeated initializations:

- **New genuine JEPA:** learned context encoder, EMA target encoder and action-conditioned latent predictor.
- **JEPA ablation without response-preserving term:** identical architecture and budget, with only the proposed paired-response term removed.
- **Historical fixed-PCA predictor:** existing implementation and weights, retained as baseline.
- **Ridge on flattened admissible histories:** regularization selected on development only.
- **Direct predictor:** same admissible evidence and matched tuning budget, predicting the physical target directly.
- **Zero-effect predictor:** signed paired difference set to zero.
- **Privileged projection diagnostic:** true future encoded by the target encoder/PCA to quantify representation loss. Clearly label it as inaccessible at inference; never rank it as a deployable model.

The response-preserving term, if used, is computed only from training-family paired outcomes. It must not expose sibling/query outcomes to the inference pathway. Keep a no-term ablation to isolate its contribution. The predictor architecture, latent width and all other training choices remain fixed between the two JEPA arms.

## 5. Primary and safeguard metrics

**Primary:** per-family RMSE (mm) of the signed terminal forward-travel difference between the paired surface outcomes, averaged equally over the predeclared action set. Compute each world's prediction independently; pair predictions only in the evaluator after both are saved. The family is the sampling unit.

**Safeguards and secondary outcomes:**

- raw ordinary-trajectory RMSE across all declared channels and horizons;
- per-action signed-effect RMSE and effect-amplitude retention;
- joint latent forecast loss and anti-collapse statistics;
- calibration/coverage of predictive intervals, if the model emits distributions;
- zero-response false-positive magnitude;
- seed-to-seed and family-level paired uncertainty;
- all planned actions, not a selected favorable command.

Report projection/reconstruction error, latent prediction error and physical readout error separately. Never infer signed-effect skill from amplitude retention or latent loss alone.

## 6. Predeclared analysis and stopping rule

Before new data are generated, fill in and freeze:

- minimum worthwhile paired-effect RMSE reduction over the strongest development-selected simple baseline;
- maximum tolerable increase in ordinary-trajectory RMSE;
- minimum number of independent training families and paired initializations;
- fixed action/horizon set and multiplicity treatment;
- family-clustered uncertainty procedure and the rule for paired fit variation;
- stopping rule if the gain interval misses the minimum margin or a safeguard fails.

Do not reuse the historical 5% all-action energy criterion as a substitute for the paired-effect estimand. The existing negative result remains visible. Do not open the confirmation split to tune the architecture or readout.

## 7. Required implementation and verification outputs

- experiments/microduck/jepa.py: context encoder, EMA target encoder, action-conditioned predictor and latent objective.
- experiments/microduck/train_jepa.py: deterministic training, explicit EMA schedule, train-only transforms, checkpoint metadata and per-term loss logs.
- experiments/microduck/evaluate_jepa.py: leakage-safe per-world predictions, signed paired effects, baseline comparisons and family-level intervals.
- research/jepa-architecture.md: tensor contract, architecture dimensions, EMA schedule, objective and anti-collapse diagnostics.
- results/jepa/development.csv plus immutable config, split manifest, seed list and model hashes.
- Tests for EMA updates, stop-gradient target, no target-pair input, no cross-world prediction leakage, deterministic inference, and exact action/horizon ordering.

A JEPA implementation is not complete merely because the files exist. Before scoring, verify that (a) target encoder parameters change only through EMA, (b) target encoder gradients are absent, (c) predictor output depends on action and horizon, (d) target-pair observations are absent from inference, and (e) latent variance does not collapse.

## 8. Decision gates

- **Gate A — implementation validity:** all architecture and leakage tests pass. Otherwise stop; no scientific score is reported.
- **Gate B — representation validity:** target embeddings are non-collapsed and stable across seeds, and the EMA target behaves as specified. Otherwise revise only the implementation, using development data.
- **Gate C — predictive value:** the JEPA beats the strongest matched simple baseline on the primary signed-effect metric and meets ordinary-trajectory safeguards. Otherwise reject the proposed representation mechanism and report the negative result.
- **Gate D — confirmation readiness:** freeze code, model, readout, comparator, split, margins and analysis before opening untouched families. Confirmation is a separate action and must not be silently inferred from development success.

## 9. What this step establishes—and does not

This protocol corrects a category error in the current pipeline: a fixed-PCA supervised predictor is not, by itself, a JEPA. It makes the required world-model mechanism explicit and creates a falsifiable route to test whether a learned predictive representation improves compositional physical forecasting.

No claim of JEPA superiority, world-model progress, generalization or paper readiness is made until the model is implemented, independently tested and empirically compared under this protocol.
