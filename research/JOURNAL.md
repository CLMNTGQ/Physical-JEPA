# Physical-JEPA · Experiment notes

These development experiments explain specific forecasts, limits and negative results. The linked designs and evidence retain their original scope. See [the research direction](direction-a.md) for the current scientific position.

## What should a three-bit capsule compute? · 2 January 2027

[Eight-page note](../capsule/architecture/composition/Capsule-JEPA-Composition.pdf) · [Implementation, records and replay](../capsule/architecture/composition/README.md)

**Prediction.** We fixed the [finite test](../capsule/architecture/composition/PROTOCOL.md) and [forecast digests](../capsule/architecture/composition/forecasts.json) before scoring. The writer uses four local readings and stores three computed bits before the command arrives. For a rank-three bilinear family, six profiles per role reveal the grouping and two adaptively chosen profiles identify the basis. A fixed universal design needs ten per role. This is a count under specified assumptions. The two designs need not leave the same test profiles.

All 21 [panels](../capsule/architecture/composition/scores.json) recover both triples uniquely. The mean maximum interaction error on held profiles is below $10^{-12}$ without noise and 0.182 at calibration radius 0.10. The best-fitting raw deletion scores 4.097 and 4.090 respectively. Exhaustive feature search matches the writer. We stopped the neural comparison as planned.

**Target construction.** In a [separate diagnostic](../capsule/architecture/composition/TARGET.md), five archived teachers act on synthetic perturbations of 32 stored references. Every case requires four bits after embedding object offsets and three when removing those offsets first. These operations define different targets. The latter is exactly expressible with seven local features. In a follow-up [width comparison](../capsule/architecture/composition/expansion.json) on the same corrected nonlinear target, the median relative error falls from 4.89% at three features to 0.18% at six. The complete grid and known directions allow compilation. This measures target fidelity only. A linear map also removes the nuisance when applied to centered responses.

**Decision.** Retain the explicit rule. Evaluate any learned alternative on one common future under the same observations and budget. No new simulation, sensor fit, confirmation or change to the original manuscript.

## When does knowing what matters save a bit? · 1 January 2027

[Eight-page note](../capsule/architecture/selection_law/Capsule-JEPA-Timing.pdf) · [Code and replay](../capsule/architecture/selection_law/README.md) · [First protocol](../capsule/architecture/selection_law/PROTOCOL.md) · [Follow-up design](../capsule/architecture/selection_law/COMPATIBILITY.md)

**Memory and evidence.** With two common binary properties and one active among two candidates, the exact worst-case interaction budget is three bits per object if the global law is available before writing, four if disclosed at opening. With no disclosure the complete profile leaves minimax error $1/\sqrt{2}$. Repeated measurements can expose identical data under swapped laws. The [finite check](../capsule/architecture/selection_law/boundary.json) separates the collision from this observation limit. The earlier noisy two-cut check succeeds on 12/12 planted samples and rejects all twelve continuous controls under its assumptions.

**Learned selection fails its test.** On six paired draws with two laws, both noise levels and both measurement settings, each local writer omits one property before seeing the partner and command. With a changed setting, the JEPA, linear and direct selectors agree on 24/24 choices and predictions. With an unchanged setting the primary learns the intended pair of masks in only 1/12 cases at each noise level, against 6/12 for linear selection. Preserve the [negative result](../capsule/architecture/selection_law/scores.json). The panels share seeds and the two layouts reuse the same trained reader.

**A stricter task changes what can be inferred.** A full response must admit a common vector per code pair and command. Preserving interactions alone allows arbitrary row and column effects. On twelve fresh panels with gain +0.5 the former uniquely identifies the planted omissions in all twelve. The latter admits two or four choices per panel. The [first numerical search](../capsule/architecture/selection_law/interaction.json) left 3 of 768 candidate verdicts unresolved across all changed panels. [Integer checks](../capsule/architecture/selection_law/certificates.json) on the recorded measurements confirm the other 765 decisions and resolve the remaining three. This is a retrospective compatibility result under unrestricted per-edge artifacts.

**An acquisition effect.** On the same fresh draws, reversing the second artifact gain to −0.5 gives unique interaction choices in all twelve cases. The [linear forecasts](../capsule/architecture/selection_law/audit.json) reduce mean maximum errors by 63.9% and 64.4% with identical selected packets. The gain comes from the changed evidence and fitted coefficients. The measurement operation has no established physical implementation. A second run reproduced all eight JSON files byte for byte. [Next decision](../nextstep.md)

## Which interactions survive on a new object? · 1 January 2027

[Note, pp. 44–48](../capsule/architecture/Capsule-JEPA.pdf#page=44) · [Code and replay](../capsule/architecture/reliability/README.md) · [First protocol](../capsule/architecture/reliability/PROTOCOL.md) · [Follow-up design](../capsule/architecture/reliability/PARTITION.md)

**A failed metric.** Across six constructed laws, a teacher penalizing disagreement between repeated observations fails all four comparisons on new objects. The [interval audit](../capsule/architecture/reliability/scores.json) checks a continuous interpolation from local Euclidean distance to the learned metric. Neither endpoint nor any of the 268 open cells meets all criteria in a single setting. This rules out a simple change of that weight under the specified comparison. Isolated interior ties are excluded.

**A routing result.** Six fresh laws have two rotated binary factors, one producing a rare interaction and one producing a measurement artifact. Requiring codes to preserve the factor with the largest cross score retains at least half the signed amplitude on every tested rare contrast on new objects with independent noise. Local grouping falls below half on 52.8% in each layout. The [direct rule](../capsule/architecture/reliability/gate_scores.json) improves the mean maximum vector error in only one layout and picks the wrong factor twice. With shared artifacts it picks the wrong factor in 12/12 panels. The regularized teacher fails both primary comparisons. Both layouts reuse the same six worlds.

**Attribution and limits.** Keeping both binary factors protects the rare effect in both noise regimes at a cost on overall prediction. Identical training centroids and codes allow a [direct comparison](../capsule/architecture/reliability/robustness.json) on new objects. The direct cross rule changes 30/576 assignments across 24 panels. The singular-value bound concerns the recovery of two affine labels on these finite designs. It cannot tell which is physical. Two complete replays reproduced the two studies' forecast digests and scores byte for byte, one replay per study. Keep the physical and learned-advantage claims closed. [Plan](../nextstep.md)

## Does a better teacher change the capsule? · 31 December 2026

[Proofs, pp. 38–43](../capsule/architecture/Capsule-JEPA.pdf) · [Code and replay](../capsule/architecture/teacher/README.md) · [First protocol](../capsule/architecture/teacher/PROTOCOL.md) · [Follow-up design](../capsule/architecture/teacher/ALLOCATION.md)

**A better target in a failed primary comparison.** Freeze forecasts before scoring 32 held pairs at two new commands. Across six constructed laws, preserving the joint geometry of support changes lowers the mean maximum interaction error of the five-bit EMA model from 6.892 to 5.743 in separate blocks and from 7.443 to 5.099 with shared bodies. This hybrid explicitly uses measured differences. Neither the [primary comparison](../capsule/architecture/teacher/results.json) nor the margin attribution passes. Local grouping and ridge reach 0.663 and 0.808. The readings expose the four generating attributes and the predictor includes the law's product basis.

**Where the information disappears.** In a [retrospective audit](../capsule/architecture/teacher/attribution.json) a common ridge predictor on decoded centroids improves the same messages to 3.372 and 2.999. The best common reader with access to the answers is limited to 2.417 and 2.628. The upper and lower bounds coincide numerically on all twelve primary panels. This establishes a failure of these particular codes even though their irreducible share of pooled squared error is only 12.3% and 15.8%.

**What the teacher cannot change.** A separate [three-bit study](../capsule/architecture/teacher/allocation.json) forces twelve objects into eight codes. It uses six fresh worlds and tests both known objects and new objects in both roles without refitting. The raw EMA metric loses all four mean comparisons to Euclidean grouping. For the common-reference writer, exact projection preserves the direct metric by Corollary 25. Every direct and projected message agrees on both populations. A [subsequent enumeration](../capsule/architecture/teacher/radius.json) verifies the first possible tie over 159,027 partitions per role and seed. The median relative spectral radius for a tie in either the fitted partition or the new assignments is 2.36%. This is a finite sensitivity result.

**An exact counterexample to scalar weighting.** In a separate [one-bit construction](../capsule/architecture/teacher/repeats.json), any scalar blend of two noisy measurements leads to worst interaction error four even with the best reader. A clipped cross estimate and coordinate-wise weighting both lower that expected optimum to two. The check covers all 127 nonconstant partitions up to label exchange. It also exposes bias from clipping and from shared errors. Retain the coordinate-wise control.

**Decision.** Stop attributing a learned metric to exact projection under this writer. Test which unreliable changes can be removed without suppressing a rare, reproducible effect. Keep the synthetic results separate from the sensor and physical questions. [Plan](../nextstep.md)

## Can the same capsule serve two contexts? · 31 December 2026

[Proofs, pp. 31–37](../capsule/architecture/Capsule-JEPA.pdf) · [Code and replay](../capsule/architecture/partial/README.md) · [First protocol](../capsule/architecture/partial/PROTOCOL.md) · [Follow-up design](../capsule/architecture/partial/CROSSING.md)

**An unsuccessful writer.** Freeze two bits per object before the partner, command and unit linear readout are known. With 24 fitting pairs from 64 and bounded cubics, a robust search over 11,025 writer pairs reduces its full-grid bound. Its [held interaction error](../capsule/architecture/partial/results.json) rises from 1.055 for calibration-selected fixed deletion to 1.097 across 24 constructed tables. Independent squared-error grouping gives 1.029. Four strict signs are certified among 3,456 changes. Six previously exposed predictive embedding fits pass the independent veto, yet 14 of 864 held interaction vectors lie outside the assumed balls. Withhold network guarantees.

**A successful design under a restrictive assumption.** With two complete diagonal blocks and aligned, zero-sum centered interactions, a square and the opposite corner identify the missing block with minimum worst noise amplification at the minimum crossing count. Of [8,008 masks](../capsule/architecture/partial/design.json) exactly 16 attain the optimum. With the same 42 fitting pairs by count, the mean maximum uncompressed error falls from 0.10846 to below $10^{-13}$ on 24 fresh cubic tables. The [six exposed JEPA fits](../capsule/architecture/partial/crossing_results.json) improve from 0.95544 to 0.71189. Direct and fixed teachers improve too. Only 12 of 16 equivalent masks beat the control on average. The [quantized pilot](../capsule/architecture/partial/correction.json) reverses even before correcting a batch-dependent quantizer tie. We retained its original prediction record, froze the eight object codes per side and labeled the correction retrospective.

**A memory limit.** The two-bit rules tested in the follow-up lose much of the recovered interaction. This alone cannot establish a capacity limit because a dedicated four-by-four reader is exact on T at two bits per role. In a separate [retrospective audit](../capsule/architecture/partial/contexts.json), require one reader to serve S and T. S includes ten fitting pairs. Maximizing over the two blocks and the three command knots, the exact optimum averages 0.27638 across 24 recovered tables. Theorem 22 covers partial overlap of the two codebooks. A third bit on either side suffices for exact recovery here. It selects a local group and doubles table storage. No claim follows for unseen contexts.

**An encoder mechanism.** A collision disables the bilinear interaction gradient on the opposite role. A [necessary separation term](../capsule/architecture/partial/latent.py) acts directly on one bit in each head for a sufficiently large detached interaction. On independent inputs, [near-zero gradients](../capsule/architecture/partial/gradients.json) on either head fall from 21/64 to 0/64 at five bits. Both arms have zero at 16 bits. There were no optimizer updates. An additive teacher can have identity covariance and still provide no interaction target.

**Decision.** Test whether an observable interaction reaches the teacher, then whether preserving it helps later forecasts beyond direct targets and simple grouping at matched storage. Keep the generalization claim and sensor fitting on hold. The protocols, held results, retrospective sensitivity checks and gradient example have distinct scopes.

## Which interactions survive compression? · 31 December 2026

[Proofs, pages 25–30](../capsule/architecture/Capsule-JEPA.pdf) · [Code and replay](../capsule/architecture/evidence/README.md) · [Sealed predictions](../capsule/architecture/evidence/sealed.json) · [All constructed worlds](../capsule/architecture/evidence/results.json)

**Conditional means.** The same fitting pairs admit different hidden laws. A nine-parameter prior fixed before scoring gives a sharp interval for each effect and for a fixed choice of readers. No signed MSE ranking was determined at zero extra pairs. Six independent directions establish 8 Select 99 wins and 4 losses with 36 abstentions. Nine establish 34 wins and 14 losses. Nine bodies on one support give only rank one. On 48 constructed worlds all in-family declarations hold. A held-only perturbation defeats every validation check. The full model beats the smaller heads. The 255-column comparisons match linear algebra after feature construction. Selection and certification cost extra.

**Frozen predictors.** All 21 settings fail the degree restriction. We therefore ask a different question about every compatible output of a known predictor. Using the same hidden sign whenever the same object occurs raises the share of determined interaction signs from 57.89% to 89.95% on [restricted pairs](../capsule/architecture/evidence/frozen.json). The same network calls supply both methods. On the [entire population](../capsule/architecture/evidence/collisions.json) the conditional rule reaches 83.21%, versus 83.92% for always keeping sign six. Distinct messages still leave 13.64 percentage points unresolved for the conditional rule. The grid and fitted models are exposed. These counts describe the predictor only.

**Implications for the encoder.** Requiring every interaction sign, including ties and both orientations, costs as many messages as exact interaction values. For a bounded absolute error, [independent pairings](../capsule/architecture/evidence/pairing.py) minimize each role's worst within-code change of partner effects. On a complete scalar table, two objects per code and a block-average reader give at most twice the optimal joint error. The [counterexample and exhaustive tests](../capsule/architecture/evidence/test_pairing.py) show the constant is sharp. A model with a uniform interaction error bound can supply a surrogate table at a quantified additional cost. No such bound has been established on new physical pairs.

**Decision.** Keep both abstention tests with their respective scopes. Investigate whether a writer can preserve interactions using only observations on other pairs. No training, new physical integrations or release of the robot hold. No new claim of priority or JEPA superiority.

## Reading the same five-bit packets on a different set of pairs · 31 December 2026

[Proofs, pp. 21–24](../capsule/architecture/Capsule-JEPA.pdf) · [Reader and reproduction](../capsule/architecture/reuse/READING.md) · [All scores](../capsule/architecture/reuse/budget.csv) · [Stress test](../capsule/architecture/reuse/robustness.json)

Two small role matrices give the exact singular spectrum and worst amplification of a fixed bilinear reader when the two matching rectangles are observed. Group centering covers within-rectangle double changes with unrestricted additive effects. Moving from four-sign prefix parity to full packet parity restores rank from 286 to 304 on the compiled pilot dictionary at 512 pairs per setting. The two designs observe different pairs. A counterexample shows that two identifiable feature spaces can each interpolate all observations while predicting opposite interactions everywhere else.

With unchanged packets, select the same 99 optional products across nine settings in each fit. At 9,209 serialized bytes against 9,216 for the ordinary quadratic control, this reduces signed RMSE by 20.39% and double-change RMSE by 19.42% across five further fits. All five improve. Replacing a fixed 100 products instead raises signed RMSE by 18.69%. The selection also helps direct predictors. Its calibration considers more features. These are separate scalar readers per setting and all targets come from previously exposed models.

Of 21 other splits, 15 meet the development rule and four reverse the gain. Theorem 11 still gives perfect conditioning for the full-parity quadratic space. Orthogonality of candidate columns also holds on every alternative. Proposition 13 quantifies exactly how higher-order interactions invisible separately on calibration can reverse a win. Those coefficients are unavailable to a reader. Keep the claim conditional on design. Before a larger study, test an independently justified bound or explicitly report the ambiguity. No new integrations, training or physical data in this follow-up.

## Capsule-JEPA · 31 December 2026

[Theorem 7 and proofs, pp. 12–20](../capsule/architecture/Capsule-JEPA.pdf) · [Reproduction](../capsule/architecture/reuse/README.md) · [Protocol](../capsule/architecture/reuse/PROTOCOL.md) · [Transfer](../capsule/architecture/reuse/TRANSFER.md)

A switch decides which of two signs to send, retaining its selector. The image of input polynomials under conditional expectation has an exact dimension for disjoint switches with local, full-support and conditionally independent missing signs. With 16 transmitted bits, one switch needs 150 nonconstant features to span the whole quadratic image. Two need 165. For bilinear recombination under the additional two-role assumptions, the [compiler](../capsule/architecture/reuse/opening.py) agrees with enumerating four or sixteen completions to within 3.56e−15 in float64 on the tested examples. A toy case reverses the ranking of two encodings when one product is added. A separate counterexample rules out independent selection as a general optimum.

One five-bit policy per role serves all three speeds. On the [pilot](../capsule/architecture/reuse/results.json) it improves signed support-change RMSE by 17.38% against both fixed controls on the opposite-parity pairs. The four-sign selector replicates the one-sign messages. The coordinate sweep has median gain zero. For transfer, restore the historical training arrays once, using existing weights and verifying all 21 pilot arrays. No new evaluation trajectories or training. On the separate unquantized grids, [recalibration and unchanged masks](../capsule/architecture/reuse/transfer.json) give +4.90% and −5.97% reductions. Both pass on only two of five further fits. The rule fails to generalize under the planned criteria. Repeated fits share data. Scores target network responses.

[Capacity analysis](../capsule/architecture/reuse/capacity.json) on all exposed tables finds that the extra triples close the gap for a degree-two projection and barely affect the full network. Of the [remaining squared gap](../capsule/architecture/reuse/residual.json) to the unrestricted packet reader, 92.47% involves both roles. Equal-parity calibration hides 18 directions for the quadratic and compiled dictionaries, 200 for cubics on both roles. [Proposed pairs](../capsule/architecture/reuse/design.json) restore noiseless rank. They have not been used to refit a reader. Test at a common observation budget on independent codes before considering sensor fitting. Physical, JEPA-specific and novelty claims remain open.

## Learning the last bit before choosing a partner · 31 December 2026

[Design](../capsule/architecture/adaptive/DESIGN.md) · [Primary results](../capsule/architecture/adaptive/results.json) · [Proof data](../capsule/architecture/adaptive/certificate.json) · [Follow-ups](../capsule/architecture/adaptive/README.md)

Each object keeps four signs and uses them to choose one of two more. On a single frozen model, independent scalar selection reaches 0.16715 model mm against 0.19611 for global RMS selection. It wins seven of nine cells. The body always keeps sign six. The support choice varies. Every scalar calibration optimum is unique up to labels among balanced pairings. Relaxing balance improves calibration on every fold and degrades signed trajectory fidelity on all nine scored cells.

The embedding target wins only three of nine comparisons against scalar selection. Full trajectories come within 1% of its pooled error. An exploratory split excludes all scored combinations and their completions from policy fitting and withholds the scored speed. Independent selection wins 16 of 18 cells, with both reversals at radius 1 and 0.60 m/s. The shared network still supplies both the target and the reading operation. These folds overlap. Next isolate dependence on the chosen model and the order of the signs. The reference gain analysis uses a constructed example. No physical replication or sensor training occurred.

## Capsule opening under a change of partner · 30 December 2026

[Note and derivations](../capsule/architecture/Capsule-JEPA.pdf) · [Implementation and reproduction](../capsule/architecture/README.md) · [All cases](../capsule/architecture/transfer.json)

On new synthetic messages from the frozen pilot, projecting products of signs to six features reduces median relative squared interaction error from 7.129% to 1.639% on random splits and from 5.810% to 0.396% on parity splits. The projections add 252 shared weights. Scalar features selected directly on displacement win all parity cases on that output and 25 of 54 random cases. These are overlapping code grids of one predictor. There are no new physical observations, trained sensor writers or JEPA-specific gains.

The training manifest has no independent cycle at any single command. With arbitrary per-object effects, this cannot isolate the interaction. The code checks both unsupported contrasts and noise amplification on identifiable ones. [Next steps](../nextstep.md) keep the physical controls and reserve new measurements for a justified protocol.

## Capsule writing under a signed-effect constraint · 30 December 2026

[Exact tolerance](../capsule/architecture/writer.json) · [Mask selection diagnostics](../capsule/architecture/selection.json) · [Independent check](../capsule/architecture/check_lp.py)

For fixed messages on a complete scalar grid, the maximum cycle mean of the difference constraints gives the exact worst-case error floor. A separate linear program agrees across all 108 omissions. A uniform average over the four possible completions achieves a sharp 1.5 approximation when each message has two compatible objects on each side.

On the frozen model's code grid the five-bit selector wins seven of nine cells against dropping the lowest-variance sign, and ties direct worst-case calibration in every cell. Each scored cell's speed and radius are excluded from mask selection. The network has seen those commands. The diagnostic gives a bound for known packet assignments and a way to falsify them. It does not show that the learned sensor writer finds such assignments.

## Load and surface seam

The ballast changes trunk mass and inertia. The far tile changes both friction and the solver time constant. Interpret them jointly. The held pair is the load and complete scene. Exclude the early collection with a duplicated reference.

[microduck-design](microduck-design.md) · [microduck-results](microduck-results.md)

## Scalar memory

The scalar embedding lost to direct regression on the reduced tasks. Preserve decision regret alongside accuracy because the mistakes can differ in cost.

[problem](problem.md)

## Path length

Training on three edges and testing longer paths did not establish general compositional transfer. Masking the final record slightly improved the seven-edge walking result.

[composition-lock](composition-lock.md)

## Material replacement

The evaluator varied material persistence while holding the recorded history fixed. The new mixture probability cannot be inferred from those unchanged records alone. Preserve the P1b stop.

[contact-protocol](contact-protocol.md)

## Command allocation

Reassigning the same command budget removed exact collisions in the informative layout. That alone did not improve the predicted signed response.

[preload-lock](preload-lock.md) · [preload-theory](preload-theory.md)

## Sensor-dependent path weights

Removing the sensor inputs to the weighting network isolated schedule information. The sensor gate beat the command gate in one of five paired fits.

[reliability-design](reliability-design.md) · [train](../experiments/microduck/train.py)

## Coverage and risk

The command-specific calibration checked paired coverage, width, contact exposure and perturbations. Predicted spread ranked actual errors poorly. Recalibration by layout limits width comparisons.

[diagnostics](../experiments/microduck/diagnostics.py)

## Privileged tile identity

With both cost matrices available, identity changed at least one best action in 20 of 128 families. Mean avoided distance was 0.029 mm. This bound excludes any cost or benefit of moving.

[value](../experiments/microduck/value.py)

## Frozen target audit

The true-future reader still trailed direct prediction. Its small gain over the JEPA reversed under launch exchange. Keep future information confined to diagnosis.

[paired-replay-design](paired-replay-design.md) · [paired-replay](paired-replay.md)

## Low-rank correction

The latent comparison passed on both blocks. The forward response failed against equal-rank variance and direct supervision. Retain the failed physical comparison.

[response](response.md) · [action-contrasts](action-contrasts.md) · [readout](readout.md)

## Threshold response by command

Frozen predictions improved on zero and the fixed teacher in all fifteen mode–speed cells. They led all alternatives in both blocks in three cells and one of five speed contrasts. The main comparison remains closed.

[use23](../use23/README.md) · [AUDIT](../use23/AUDIT.md)

## Physical memory under a bit budget

On two exposed guide panels, four bytes per object retained the JEPA endpoint error within 1.4%. Compressing the input traces instead required eight bytes to stay within the 5% tolerance across all larger budgets. The 16-bit candidate failed its comparison. A donor body reveals a mixed-panel failure even without compression. The post hoc law breakdown is descriptive.

[Protocol](../capsule/DESIGN.md) · [Results and demo](../capsule/README.md) · [Follow-up](../capsule/AUDIT.md)

## Encoding responses to future partners

At 16 bits, encoding a weighted response curve before the partner is known cuts change RMSE by 45.9% and 27.8% against the same physical operator applied after compression. The original JEPA still wins on mobile. The body proxy underestimates the mass on this unseen rig. The calibrated catalogue and non-JEPA controls preclude a general advantage claim. The first discrete implementation failed free motion and was corrected before replaying all forecasts.

[Results](../capsule/inertia/README.md) · [Derivation](../capsule/inertia/THEORY.md) · [Follow-up design](../capsule/inertia/CURVE.md)
