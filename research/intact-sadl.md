# What do INTACT and SADL tell us about physical prediction?

28 December 2026 · Focused review of two preprints and their released code · [Study objective](../nextstep.md) · [Results in millimetres](centred.md)

**A command can be easy to recognize even when its effect is hard to predict.** Does an encoder preserve variation across observations? Does this variation predict a signed change in travel when load and support are recombined on a new launch? The second question remains open. This review includes new diagnostics on our own historical exports. Neither external system was retrained.

## INTACT learns how to act from a visual goal

Sun et al., [INTACT, v2](https://arxiv.org/html/2607.26056v2) · [Code at 69f8a2e](https://github.com/zju3dv/INTACT-JEPA/tree/69f8a2e96c00417a1df1b321e736d2e2634ebe30)

The same action predictor receives the current embedding, an intended latent displacement and the preceding action. One training call uses the observed change between consecutive embeddings. Both ends receive gradients. The second uses the displacement to the demonstrated goal, with gradient stopped through that goal. Both predict the demonstrated action. [Training](https://github.com/zju3dv/INTACT-JEPA/blob/69f8a2e96c00417a1df1b321e736d2e2634ebe30/train.py#L79-L231) combines their negative log likelihoods with forward latent prediction and SIGReg. The [Direct controller](https://github.com/zju3dv/INTACT-JEPA/blob/69f8a2e96c00417a1df1b321e736d2e2634ebe30/jepa.py#L164-L278) receives current and goal RGB at deployment. It extends one planned sequence with the learned dynamics, without searching over candidate sequences. Guarded A adds a local search.

The authors report averages across PushT, Cube, Reacher and TwoRoom, except in the last row. These are control successes. Compare entries **within each row**.

| INTACT v2, Section IV | Comparison | What it tests |
| --- | --- | --- |
| Separate models, one epoch | Pure CEM 80.86% with 9,000 candidates, actor-on CEM 94.61%, Direct 95.61%, Guarded A 96.58% with 384 candidates | Much of the gain is already available through the actor. |
| Joint encoder, five epochs | Local only 68.19%, goal only 84.92%, both 91.22% | Local action supervision helps beyond learning from the goal alone. |
| Same joint INTACT encoder, five epochs | Actor disabled with Pure CEM 70.08%, Direct 91.22% | The controller changes success even with a fixed encoder. |
| Separate PushT run, one epoch | Shared action operator 87.56%, independent operators at matched parameter count 85.00% | Sharing helps in this particular comparison. |

The expert data constrain the action law on demonstrated transitions. MicroDuck gets a command at prediction time and no achieved goal image. A material that causes slip may be a nuisance for action recognition and essential for distance prediction. Evaluation matters too. In the INTACT appendix, 38.38% of valid Cube pairs start inside the official success threshold. CLEAR Moderate excludes initially solved pairs and changes sampling. For [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/resolution.md), report all-fail and all-success ties separately. A common optimal action can be useless on both materials.

## SADL checks what survives upstream of a projector

Sun et al., [SADL, v2](https://arxiv.org/html/2611.21596v2) · [Code at 193a506](https://github.com/zju3dv/SADL/tree/193a50621ddfc47a5a5f07c5a93c700b2b22fefc)

A BatchNorm projector can remove a component shared across samples. Its output Z may have healthy dispersion while most of the encoder H energy is in that common component. A penalty on Z can miss the failure upstream. The [implementation](https://github.com/zju3dv/SADL/blob/193a50621ddfc47a5a5f07c5a93c700b2b22fefc/src/model/collapse_study/regularizers.py#L606-L848) detaches Z in the additional term. At the default mixing exponent, demand q combines realized output regularization and output excitation by their geometric mean. Supply k is the smaller of encoder excitation and transfer measured with regularized canonical correlations. The added loss is the squared positive part of log((q + ε)/(k + ε)). It supplies a gradient to H when variation or transmission falls short and adds no inference parameters.

- **Matched comparison.** In Table 4, joint four-task INTACT Direct with SIGReg at epoch one improves from 28.2 ± 6.4% to 95.6 ± 0.2% with SADL. These are means and sample standard deviations across three training seeds. The joint comparison holds attention backends fixed. The single-task block changes backend. The INTACT paper's 95.61% is a separate task-specific result.
- **Independent diagnostic.** In Table 1, Flash LeWM with SIGReg ends epoch two with five collapsed runs out of ten, versus zero with SADL. The same table's separate Flash INTACT comparison is 45.8% versus 95.4% at epoch one.
- **Release check.** The repository's [evaluation table](https://github.com/zju3dv/SADL/blob/193a50621ddfc47a5a5f07c5a93c700b2b22fefc/RESULTS.md) reports multi-task INTACT Direct at 94.78 ± 0.35% under its stated FP32 evaluation. Keep that release result separate from the paper's training comparisons. The [run matrix](https://github.com/zju3dv/SADL/blob/193a50621ddfc47a5a5f07c5a93c700b2b22fefc/src/matrix.json) records settings such as the attention implementation and loss weight.
- **Scope.** The projector invariance argument concerns BatchNorm. The transfer statistic captures second-order association. Our [model](../sweep/sensor_jepa.py) uses per-clip LayerNorm, a moving-average teacher and a variance penalty on source tokens. There is no equivalent shared BatchNorm projector. The paper's collapse threshold and loss weights cannot qualify our model.

## Two tests on MicroDuck

We used the five unmodified exports on 32 previously exposed families under the [historical motor mapping](../sweep/MOTOR-AUDIT.md). Weights, readouts, command menu and split stayed fixed. These post hoc checks do not constitute independent confirmation.

[Design](geometry-design.md) · [Implementation](../sweep/geometry.py) · [Retrieval](../sweep/retrieval.csv) · [Geometry](../sweep/geometry.csv)

### 1. Which command produced this observed motion?

Match the observed trajectory to eight commands in a different family and launch by cosine similarity, without fitting. Centre over commands. Repeat on the difference of tile effects at 120 g and 15 g in feature space. The evaluator sees all four outcomes and all commands. Exact ties receive fractional credit. Averaging all cyclic label shifts gives 12.50%.

| Actual future representation | Motion | Centred load-by-tile interaction |
| --- | ---: | ---: |
| Standardized sensors, 160 dimensions | 88.63% | 18.51% |
| Fixed random projection, 32 dimensions | 86.85% | 16.99% |
| EMA teacher, 32 dimensions | 81.49% | 17.56% |

The teacher preserves much of the command signal in ordinary motion. The raw sensors also lose most of it under differencing. There is no clear advantage here over the simple controls. This is a retrieval diagnostic with privileged futures, distinct from both INTACT's trained inverse actor and a prospective physical forecast.

### 2. Are all clips mapped to the same code?

Ranges across five training seeds. Variation is the fraction of total energy remaining after subtracting the global mean. Effective rank is the exponential of entropy of the normalized centred covariance eigenvalues, verified by singular value decomposition. The final column removes one mean per command and divides remaining energy by global centred energy.

| 32-dimensional stage | Clips per seed | Variation | Effective rank | Within command |
| --- | ---: | ---: | ---: | ---: |
| Source encoder before LayerNorm | 20,736 | 83.36–88.91% | 3.71–5.54 | — |
| Source encoder after LayerNorm | 20,736 | 82.66–87.76% | 4.02–5.80 | — |
| Future teacher before LayerNorm | 18,432 | 83.93–89.37% | 6.03–7.45 | 48.53–57.47% |
| Future teacher after LayerNorm | 18,432 | 87.13–91.09% | 6.95–7.59 | 41.38–52.18% |
| Mean teacher code over two launches | 9,216 | 85.86–90.04% | 6.15–6.72 | 34.94–46.23% |
| Forecast from sources and candidate command | 9,216 | 70.53–79.65% | 2.67–3.35 | 38.72–56.87% |

The final representations vary across samples. Forecasts concentrate that variation in fewer directions even after averaging the two observed launches per query. Two launches only approximate the conditional mean. Forecasting could legitimately suppress unpredictable variation. A lower rank alone does not establish a defect. The within-command share can still include nuisance variation. These are final checkpoints only. We have no training-time test of the SADL mechanism.

### What decides the scientific claim?

The [physical test](centred.md) measures R, the signed load-by-floor interaction minus its mean over the eight commands. Predicting zero gives 3.568 mm RMSE. The frozen JEPA gives 3.617 mm. Even the reader of actual future sensors moves from 2.776 mm to 4.572 mm when the launch changes. This leaves repeatability and access to the relevant signal unresolved. [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/CONTACT.md) independently found that command 5 missed the plate throughout the first reference screen. No regularizer can extract a material distinction from identical traces at that fixed start.

## Where a contribution might remain

[LeWorldModel](https://arxiv.org/abs/2603.19312) already combines latent prediction and Gaussian regularization. [SMWM](https://arxiv.org/abs/2606.20104) uses inverse dynamics to preserve controllable features. [Delta-JEPA](https://arxiv.org/abs/2606.31232) investigates action sensitivity through latent differences. [PSG-JEPA](https://arxiv.org/abs/2608.06799) grounds states and changes in robot proprioception. Adding an inverse loss, a difference vector or a physical readout alone would make a weak novelty claim.

**Testable question.** When a payload engages an extra spring, can a model trained on other combinations anticipate which command changes its travel most, and by how many millimetres, on a fresh launch? Keep the signed floor effect d primary and R secondary. Remove the spring, match linear stiffness and vary preparation separately. An equally strong result without engagement weakens the mechanism.

1. Qualify the sensor paths and physical repeatability across both resolutions before fitting. Separate failure to excite the floor, insufficient observations and loss of information in the model.
2. On eligible development data, compare ordinary JEPA and the [cross-launch objective](../AIDR/0024-test-centred-interaction-alignment.md) with the same encoder, data and compute. Retain zero, direct interaction regression, kernel, mechanics, recurrent and shuffled-pair controls. Record rank and within-command variation through training on a fixed training-only set.
3. In a separate ablation, add local inverse supervision on fitting transitions only. Remove command fields and previous actions from the inverse branch because the commands are constant. Full INTACT would additionally require demonstrated goals and a compatible actuator interface. Change one objective at a time.
4. Consider a separate regularizer trial only if training shows loss of useful variation. Match normalization, backend and budget. Reject an improvement confined to rank, action recovery or same-launch reading. Require physical gains with predeclared margins on unseen families and protected endpoint accuracy.
5. Probe-or-Step must compare the same motion with and without its paid reading against the best free decision. Goal-directed action selection alone leaves that information value unidentified. Démiurge remains shared simulation infrastructure.

Run `bash sweep/verify_interaction.sh --cache /path/to/verified/futures` from the repository root, or use the [asset-based replay](centred.md).
