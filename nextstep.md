# MicroDuck · Two studies and one shared MuJoCo simulator

**2 January 2027 · Controlled development · No robot transfer or confirmation**

[Démiurge](https://github.com/CLMNTGQ/Demiurge) supplies simulation and engineering checks. [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA) owns the prediction study and [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step) owns the decision study. The software is independently runnable. The studies exchange versioned evidence, with separate access rules for model inputs, decisions and evaluation.

## Active directive · 1 January 2027

**Prioritize the [Capsule-JEPA architecture](capsule/architecture/README.md) and its mathematics.** The current work covers finite memory, the interaction operator and what can be learned from the available pairs. Keep the earlier prediction and exploration claims closed. No new physical campaign, sensor training, confirmation draw, learned policy, robot transfer or change to the original manuscript. The [architecture note](capsule/architecture/Capsule-JEPA.pdf) is a separate research draft. The review dates below are proposals.

| Completed development work | Consequence |
| --- | --- |
| 18 · [Grounded link](https://github.com/CLMNTGQ/Demiurge/blob/main/mode_test/README.md) | 280/280 paths passed. Locking preserves local force. Walking remains unqualified. |
| 19 · [Forecast replication](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/mode-transfer.md) | The kernel wins on the mixed system. Direct signed prediction wins on the nominal mobile system. Stop the broad claim. |
| 20 · [Physical properties and interventions](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/mode-latent.md) | No unique property identified. Forecasting the effect of releasing the link loses to zero change. Threshold response remains an exploratory observation. |
| 21 · [Active movement](https://github.com/CLMNTGQ/probe-or-step/blob/main/active_test/README.md) | Waiting and correcting reaches the perfect-information bound in 30/30 primary contexts. No basis for learned exploration on this panel. |
| 22 · [Numerical propagation](https://github.com/CLMNTGQ/Demiurge/blob/main/propagation/README.md) | A single 5 ms integration change causes 58/756 endpoints to exceed 5 mm. Preserve the walking hold. |

### Cycle 22 measurement review · complete

At 0.50 m/s, [continuous source histories](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/measurement22/README.md) first differ on the 40 ms sample across all matched families. This assumes the same physical parameters on both sides. The [single-bit audit](https://github.com/CLMNTGQ/probe-or-step/blob/main/measurement22/README.md) gives mean error 49.16% at 40 ms and 29.80% at 100 ms under its own noise and launch grid. The two measurements have different meanings. There is no evidence of a learned advantage or decision transfer.

### Cycle 23 · 30 December 2026 · complete

| Question | Evidence and decision |
| --- | --- |
| Do early policy changes cause every numerical violation? | [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/prefix23/README.md) replayed 144 walks. With identical policy outputs for 100 ms, six of nine launch perturbations that previously exceeded 5 mm still exceed it. All six are forward walks. Keep walking on hold. |
| Can unknown parameters hide a change of law? | [Source search](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/ambiguity23/README.md) found 2,727 of 3,840 directed matches with at least 10% ideal identification error and a signed answer gap of at least 1 mm at 40 ms. None meet both conditions at 60 ms. These comparisons reuse 384 families. A linearity test detects the spring in all original 500 ms on-law packets. |
| Does the learned response scale with the command? | The [difference-loss JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/use23/README.md) improves on zero and the fixed teacher in 15/15 mode–speed cells. It leads every alternative in both blocks in 3/15 cells and 1/5 extreme-speed contrasts. The kernel wins the nominal mobile contrast. Keep the broad claim closed. |
| Does buying information require a different first move? | [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/headroom23/README.md) verified that at least one free optimum is also optimal with both readings in all 78 nominal contexts for any prior. This uses the actual correction menus and independent midpoint bits. A five-point purchase helps in ten equal-prior stiffness cases. Stop the active-movement claim here. |

### Capsule-JEPA · Physical-JEPA development only

The [finite-memory pilot](capsule/README.md) reuses the fitted models and exposed guide families. At 32 bits the endpoint error stays within 1.4% of its uncompressed value. The original model still misses the effect of replacing the body on the mixed guide. The [sign analysis and response-curve test](capsule/inertia/README.md) confirm a sign reversal on 128 matched spring cases. At 16 bits the support code improves within the same operator, but the body estimator fails on a new coupled rig. Earlier claims remain closed.

**Architecture progress.** [AIDR-10](AIDR/10-seal-messages-before-recombination.md) fixes the information boundary. The [working note](capsule/architecture/Capsule-JEPA.pdf) gives a decomposition, a contrast identifiability test and tight noise bounds for fixed features. The [frozen-model diagnostic](capsule/architecture/transfer.json) favors products projected to width six over six raw signs. Direct scalar features remain competitive. The old training graph has zero independent cycles per command, even with 2,304 pairs.

**Writer diagnostic.** An [exact tolerance bound](capsule/architecture/writer.py) and an [independent linear program](capsule/architecture/check_lp.py) agree on 108 mask and radius combinations. In [five-bit tests](capsule/architecture/selection.json), prioritizing signed effects beats the lowest-variance rule in seven of nine cells. A direct calibration rule selects the same bits. Treat the bound as a diagnostic of information loss.

**Adaptive writer.** [Selecting a bit from four known signs](capsule/architecture/adaptive/README.md) reduces signed RMSE by 14.77% against a single global RMS choice. Independent and joint scalar selection attain the same certified optimum on all nine balanced calibration grids. In a separate follow-up with the scored pairs and speed withheld from selection, the reduction is 8.00% against a prefix-matched global choice. Direct trajectory selection is competitive with the learned embedding target. This checks fidelity to one predictor only.

**Conditional reading.** [Theorem 7](capsule/architecture/Capsule-JEPA.pdf) gives the minimum number of features in a fixed dictionary spanning the conditional means of all degree-bounded predictors under local, independent hidden signs with full support. For quadratic inputs and one switch, a 16-bit packet requires 150 nonconstant features. A [compiled opening](capsule/architecture/reuse/opening.py) uses the same interaction width and command kernel. The assumptions and numerical checks appear on pages 12–14.

**Results for the [original review plan](capsule/architecture/PLAN.md).** The reviews below concern proposed dates, with the first two comparisons already complete. The [research log](research/JOURNAL.md) records the negative results.

| 2027 | Question | Decision |
| --- | --- | --- |
| 5 January | Can the same bytes serve all three commands? | [One sign suffices on the pilot](capsule/architecture/reuse/results.json). Signed error falls by 17.38% over both fixed controls on the opposite-parity grid. A four-sign policy sends exactly the same messages. |
| 12 January | Does that result transfer? | [No under the proposed criteria](capsule/architecture/reuse/transfer.json). Recalibration reduces error by 4.90% and unchanged policies increase it by 5.97%. Each clears only two of five further fits. The median gain across 225 layouts is zero. Retain the theorem and restrict the empirical result to the original setting. |
| 19 January | Is sensor fitting justified? | Hold. The [capacity check](capsule/architecture/reuse/capacity.json) isolates a large error in approximating the uncompressed network. [Mixed terms](capsule/architecture/reuse/residual.json) account for 92.47% of the remaining squared gap between the compiled dictionary and an unrestricted packet reader. The sign distribution and feature rank on actual histories are unknown. |

**Reading at fixed storage.** [Theorem 11 and Propositions 12–13](capsule/architecture/Capsule-JEPA.pdf) distinguish identification in a fixed feature space from prediction under omitted interactions. On a new choice of 512 pairs per setting, the compiled span has rank 304/304. The [shared product reader](capsule/architecture/reuse/READING.md) improves signed error by 20.39% against the ordinary quadratic reader at 9,209 versus 9,216 serialized bytes. All five further fits improve on full parity. Four of 21 [alternative splits](capsule/architecture/reuse/robustness.json) reverse the result. Direct predictors also benefit. This is a statement about model fidelity under a specified pair design.

**Sufficiency and abstention.** [Pages 25–30](capsule/architecture/Capsule-JEPA.pdf) cover conditional means, all completions of a fixed predictor, exact memory and balanced pairings. The [registered mean test](capsule/architecture/evidence/PROTOCOL.md) recovers all 48 reader rankings at nine independent observations. Nine repetitions on one support recover none. The mean assumption fails on all frozen settings. [Reading shared hidden states](capsule/architecture/evidence/README.md) adds 64,634 determined interaction signs on the selected rectangles. The full-grid comparison includes collisions and favors a fixed rule over the switch. No physical or JEPA-specific gain follows.

**Missing pairs and shared memory.** [Pages 31–37](capsule/architecture/Capsule-JEPA.pdf) complete the partial-table plan. The [two protocols and results](capsule/architecture/partial/README.md) rule out the proposed robust writer gain. For the aligned cubic family, picking a square and a corner identifies the missing interaction at minimal cost. The learned models violate that family. The [two-context control](capsule/architecture/partial/contexts.json) shows that the exact two-bit optimum can be positive even when a dedicated reader would solve either context. An extra local group bit on one role solves this special case at double the table storage.

**Teacher geometry and compression.** [Pages 38–42](capsule/architecture/Capsule-JEPA.pdf) and [two finite studies](capsule/architecture/teacher/README.md) separate target quality, reading and writing. At five bits the primary candidate improves on unprojected EMA but loses to local grouping. A reader given the answers cannot close the gap using the same bytes. With three bits and common reference partners, a teacher preserving all observed change geometry gives exactly the same metric and messages as direct measurements. The uncorrected learned metric loses the four follow-up comparisons. Retire exact preservation as a source of a distinct learned metric for this writer.

**Repeated measurements and protected interactions.** [Pages 44–48](capsule/architecture/Capsule-JEPA.pdf#page=44) and the [complete replay](capsule/architecture/reliability/README.md) report both tests. The regularized JEPA teacher fails both protocols. A direct selection rule protects a rare interaction on new objects with independent noise even when fitted centroids do not move. With shared artifacts it selects the wrong property in all twelve panels. This is a failure of that selector. Other evidence, including variation across commands, remains available in the tested generator.

**Evidence before writing · complete.** The [timing note](capsule/architecture/selection_law/Capsule-JEPA-Timing.pdf) separates memory from ambiguity. On a full binary product the exact budget is three bits if the active property is known early and four if it is revealed at opening. A known change to one reference measurement can resolve the ambiguity. [All 24 changed panels](capsule/architecture/selection_law/scores.json) give the same selected messages for a learned JEPA and a linear rule. Retire the learned advantage claim for this task.

**Compatibility · complete.** The [whole-response test](capsule/architecture/selection_law/audit.json) and the [interaction-only test](capsule/architecture/selection_law/certificates.json) answer distinct questions. In twelve fresh panels, requiring the whole response isolates a unique writer pair. Requiring only interactions admits two or four choices per panel. Reversing the assumed artifact gain resolves every interaction ambiguity while the linear rule retains exactly the same bytes. This is a measurement and reader gain under an unverified physical assumption.

**Composition · complete.** The [three-bit study](capsule/architecture/composition/README.md) shows that computing a local relation preserves interactions every raw deletion loses. The explicit dictionary solves all clean held problems. Under the rank assumptions, eight adaptively selected profiles per role suffice and ten are required for a universal fixed design. The [target audit](capsule/architecture/composition/targets.json) isolates a separate cost. A nonlinear teacher can make an otherwise irrelevant offset consume another bit. Removing offsets first changes the target. [Seven local features](capsule/architecture/composition/expansion.json) then reproduce that target on the structured complete product using only three stored bits. This is a representability result.

**Next Capsule-JEPA test.** Does removing object effects before embedding improve prediction of a fixed interaction on unseen combinations?

1. **Check what is observable.** Define one non-additive future and its signed interaction relative to a fixed reference before choosing an embedding. Vary independent object offsets while keeping that interaction fixed. Verify that the offset assumption holds and that the observed calibration pairs distinguish the required responses. For incomplete grids use only observed rectangles or cycle contrasts. Exhibit indistinguishable completions when identification fails. Never center using a held outcome or replace a missing entry with zero.
2. **Check whether learning has room to help.** Compare a direct centered predictor, a linear projection and the explicit feature dictionary. Separate the privileged known-law solution. If the simple rules already solve the task or the required contrasts remain ambiguous, report that result and stop before training. Otherwise freeze evidence, commands, profiles, forecasts, metrics and a stopping rule in sequence. Compare the order of centering with a frozen teacher first. Isolate a moving-average teacher as a subsequent comparison. Match three logical bits per object, reader capacity, shared storage and calibration evidence. Charge any per-reference coefficients to the shared budget.
3. **Score a common held response.** Keep both layouts, block maxima, signed support RMSE, mean maximum interaction error and both weak-effect checks. Report partition changes up to relabeling and compare readers with the same packets. Require better held prediction against the strongest available data-only rule in both layouts before attributing a gain to a learned representation. Lower training loss or a closer fit to the teacher alone cannot qualify.

Keep the [original rank design](capsule/architecture/reuse/design.json) and [physical baselines](capsule/inertia/THEORY.md) within their existing scope. No new sensor fitting, physical collection, confirmation or robot training.

### Pending designs

[Forecast exchange with Probe-or-Step](research/forecast-interface.md) and [centered alignment](research/centred-alignment-proposal.md) remain proposals. No training or transfer follows from their inclusion here.

### Next decisions

1. **2 January 2027 · Démiurge.** Test the necessity of the first 20 torque-command changes on all 36 existing launch comparisons. Freeze the [intervention](https://github.com/CLMNTGQ/Demiurge/blob/main/nextstep.md) before running. Keep friction, contacts, lag and time stepping live. Require exact native copies, correct clocks and no falls. Report reversals of signed plate effects even within XY tolerance. No qualification from this diagnostic.
2. **5 January · Physical-JEPA.** Keep the 500 ms forecast and both development blocks fixed. After the capsule checks, an optional diagnostic is to decompose the existing three-speed residuals into their common mean and their centered component. Compare all models in every mode. A larger centered component relative to the kernel would localize a command-dependent error. No tuning on the two favorable settings. A separate proposal would be needed to evaluate predictive distributions on short histories.
3. **8 January · Probe-or-Step.** Stop new runs on the current menus. Reopen only for a separately motivated task with a physical movement constraint, attainable outcomes in both worlds and headroom above the fee on both goals. Check for a tradeoff between sensing quality and reachable corrections before collecting outcomes. Then compare against every tied free optimum and conditional exchange.
4. **12 January · Scientific decision.** The capsule prototype leaves confirmation on hold. A replication needs an observable property, a reason the kernel and direct signed predictor should fail, and a preregistered comparison against both, the fixed teacher, random features and a separately ranked known-law inverse. Require at least 5% lower RMSE than each data-only alternative, both blocks in agreement, paired lower bound above zero, plus useful matched changes. No change of primary, A1 or manuscript.
5. **19 January · Conditional only.** A third system and independent confirmation remain on hold. Reopen only after replication and mechanism evidence. Joint work requires the identical action sequence, including the 100 ms correction, and independent decision value. Study 01 currently predicts uncorrected trajectories. Its 0.05 mm continuous noise and Study 02's thresholded 1.5 mm noise define different observation models.

## Archived directive · cycles 15–17

**Test whether the advantage is specific to a time window in coupled systems.** On controlled guides the planned combined JEPA failed. The difference-loss JEPA was stronger than matched direct prediction and the original kernel in a secondary comparison with an attached mass. On the one-mass recombination panel the kernel won. Keep the 200 ms target and all negative results. No general JEPA advantage, robot release, use of confirmation families or change to the manuscripts.

The approved pivot permits new development learning on controlled systems independently of walking qualification. Preserve all robot restrictions. Allocate about 45% of exploration to architectures, 25% to physical experiments, 20% to simulator validation and 10% to decision controls. These are planning weights. The evidence below supersedes any broader training hold in earlier plans.

| Cycle | Evidence delivered | Decision |
| --- | --- | --- |
| 15 · Observability | [MuJoCo guide checks](https://github.com/CLMNTGQ/Demiurge/blob/main/fixtures/README.md) pass in 140 cases. [Weak references](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/fixture-ident.md) can hide an extra spring. Full histories suffice for a solver that knows the candidate laws. | Preserve both information regimes. Report the solver's structural prior. |
| 16 · Learning | [Three changes and their combination](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/fixture-learning.md) were tested at equal update budgets. Global pooling and fixed time scales do not improve the main candidate. | Stop the combination. Preserve the difference-loss JEPA and direct controls without selecting a new primary from these results. |
| 17 · Transfer | [Nine coupled settings](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/fixtures/results/coupling.csv) support a local effect, while only three favor JEPA over the full trajectory. [Paid observation](https://github.com/CLMNTGQ/probe-or-step/blob/main/fixtures/README.md) wins in 10/24 stiffness cases and 0/24 relaxation cases under equal priors. | Separate time-specific prediction from full trajectories. A two-goal decision claim fails. There is no model transfer to the correction branch. |

### Earlier plan, now evaluated

1. **29 December · Numerical extension complete.** The [native MuJoCo extension](https://github.com/CLMNTGQ/Demiurge/blob/main/fixtures/COUPLING.md) handles all nine settings. All 315 cases pass, including the 35 original coupled cases. **2 January 2027.** Review the separate walking issue and freeze the development replication design. The guide results have no walking release authority.
2. **5 January · Development replication.** Physical-JEPA records a new protocol before generating new development draws. Freeze the intervention-only JEPA, direct predictor with the same losses, plain JEPA, kernel width policy, physical solver assumptions and seed list. Compare independent draws with one and two masses, holding the source budget fixed. Keep signed effects at 200 ms primary and 160–240 ms plus full trajectories mandatory. Test time shifts by changing the coupling independently of the primary mass. Include a simple predictor of the signed difference itself and isolate reader quality. A result confined to the observed phase can only support a local claim. No tuning on evaluation families.
3. **5 January · Decision check.** Probe-or-Step first requires stable scored branches with a correction at 100 ms. Evaluate model mismatch and uncertain priors before a learned policy. Keep every free launch, including waiting, and pay once. Stop if fixed-motion improvements vanish after the best free first choice or fail across both goals.
4. **12 January · Independent decisions.** Require the predeclared 5% error reduction and consistent family blocks against matched controls on both transfer conditions before advancing a broad prediction claim. A narrower hypothesis needs its own independent evidence. Do not spend confirmation families on this pilot. Retain the original robot experiment only after its full engineering screen.

## Earlier decisions · 28 December 2026

**Candidate physical property.** Does the load change how strongly the support affects forward travel under a straight command compared with a turn? A threshold spring could engage during one stance and remain inactive during the other. The signed change in travel remains the primary target. A change in the relative response of commands is a mechanism test. A latent gain alone cannot support the claim.

| Owner | Completed check | Decision |
| --- | --- | --- |
| Démiurge | [Continuous rigid floor](https://github.com/CLMNTGQ/Demiurge/blob/main/LATERAL-SEAM.md) exceeds 5 mm on two starts out of three. [Local replay and the cone comparison](https://github.com/CLMNTGQ/Demiurge/blob/main/LOCAL14.md) show that the same initial discrepancy can precede very different outcomes. The elliptic cone fails 9/9. | Keep the reference. Isolate how a single 5 ms integration change propagates with feedback before changing the contact model again. |
| Physical-JEPA | [The predictor intervention](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/command-routing.md) reverses sign across blocks in physical units. Even [oracle scaling](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/amplitude.md) leaves 4.045 mm of signed effect error against 3.744 mm for direct XY. | Rule out a global gain adjustment as a sufficient repair. Require a repeatable physical interaction and an observable cue before opening a matched model comparison. |
| Probe-or-Step | [Additional readings](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/increment.md) from 800 to 1,200 ms clear a five-point fee against all access controls in 0/720 arc queries. [Perfect selection](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/menu-transfer.md) could clear that fee over a constant correction for only one goal. | Preserve the saved policy. Require a settled observation as a free comparator and gains across goals before treating any sensor improvement as decision value. |

1. **29 December 2026 · Engineering.** Run the [one-interval control](https://github.com/CLMNTGQ/Demiurge/blob/main/nextstep.md) on the exposed starts. Distinguish isolated deviations from accumulated sensitivity. No reference change by downstream performance.
2. **2 January 2027 · Qualification.** Require 9/9 with independent settling on the original criteria, exact replay, stable 216 branch pairs and independent starts before handing off any new bank. If the screen fails, report which labels are unstable. Do not mask failures by averaging over starts.
3. **5 January · Conditional measurement.** First measure signed travel and the load by support by command contrast in the evaluator at both steps and on independent launches. Compare with spring disabled, linear and memoryless supports. Check whether a body posture plus allowed floor history or a direct physical rule already suffices. Separately compare the settled observation with the same observation plus a fixed-motion packet on the 50 + 70 branches. Check exact overlap, noise sensitivity and conflict coverage. Reject sensor value if the improvement is explained by movement or a free launch reading.
4. **12 January · Two independent decisions.** Open a matched development comparison only for a stable, observable effect that simple controls leave unresolved. Require predictor-specific improvement over direct XY and the strongest matched simple method on the signed target. Require net information value after a single fee against all controls across blocks and goals in Study 02. If either condition fails, record the limit for that study. Transfer requires both and identical action sequences. Preserve held combinations and untouched families throughout.

### Earlier release decisions · 28 December 2026

| Owner | New evidence | Decision for the next check |
| --- | --- | --- |
| Démiurge | [Crossed settling and walking](https://github.com/CLMNTGQ/Demiurge/blob/main/LAUNCH.md) shows that each phase can produce large endpoint differences. [Reference effects](https://github.com/CLMNTGQ/Demiurge/blob/main/BODY.md) vary by numerical step and start. | Keep the 9/9 walking requirement and all independent branch checks. Compare a continuous rigid floor with the rigid seam before attributing drift to the material. |
| Physical-JEPA | [A single posture](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/body-sensors.md) carries load information for a matched command. [Forecasting a different command](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/body-forecast.md) passes in 2/4 cells at 200 ms and 0/4 at 400 ms for both simple projections. | Retain blind, direct-copy and posture controls. Require a reproducible change in physical response, with only off-pair inputs, before a JEPA comparison. Preserve the signed floor effect as primary. |
| Probe-or-Step | [Same-floor conflicts](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/launch.md) exceed what the saved corrections can resolve. The [perfect-information bound](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/menu-capacity.md) reaches only 38/720 queries above five points even with eight choices. | Separate launch information available before motion from that gained by the exploratory step. Preserve the existing decoder and pricing controls. Perfect information cannot establish value from the actual reading. |

**29 December review.** Inspect the lateral drift and the launch observation boundary. **2 January 2027.** Require the original walking criteria before rebuilding the reference and branch banks. **5 January.** Conditional on qualification, first verify repeatability and legal evidence in each study. Check command transfer and incremental sensor value separately. **12 January.** Decide on each study independently. No signal in the reference checks authorizes training, confirmation or transfer.

### Earlier controls · 28 December 2026

| Owner | Completed check | Next condition |
| --- | --- | --- |
| Démiurge | [Full policy replay](https://github.com/CLMNTGQ/Demiurge/blob/main/FEEDBACK12.md) loses alignment on all 180 cross-step paths. [Two guided fixtures](https://github.com/CLMNTGQ/Demiurge/blob/main/LADDER.md) isolate impact from slow loading. | Keep feedback active. Use [brief replay](https://github.com/CLMNTGQ/Demiurge/blob/main/SHORT-REPLAY.md) to localize divergence. Preserve the original nine-case walking screen. |
| Physical-JEPA | [Four hypotheses](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/hidden-state-design.md) separate state, recombination, threshold and command. A [body reference](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/body-reference.md) helps extrapolate to held loads. [Known mechanics](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/ramp-control.md) explains the ramp delay. | Estimate the body response and material law only from allowed histories. Compare prediction of the conditional mean under independent resets. Require evidence linking a preparation before attempting to recover its state. |
| Probe-or-Step | The [historical sensor rule](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/channels.md) resolves 9/88 incompatible arc pairs. At five points, motion wins in 70/720 queries but reading alone in 0/720 across both blocks. | Separate launch uncertainty from floor identity. Keep the 60 + 20 archive separate from the 50 + 70 engineering fork. Require reproducible correction sets, distinguishable packets and net benefit at fixed motion. |

**29 December review.** Retain these development controls and failures. The 2 January walking review still requires 9/9 and the separate branch and reference checks before study access. On 5 January, proceed only with qualified inputs and stable labels. Compare matched simple controls and bound unresolved uncertainty first. On 12 January, decide separately on forecasting and paid sensing. No training, confirmation or transfer is authorized by the reduced fixtures or historical diagnostics.

**Candidate mechanism.** Payload may change when an extra spring engages during stance, affecting a straight walk differently from a turn. Measure engagement timing, normal impulse, slip and second-stance compression with the evaluator. Repeat with the spring disabled, linear supports and memoryless controls. Persistence without the spring weakens this explanation. Test preparation history separately at fixed material.

**Held combinations.** At a 7.9 mm gap exclude both 15 g and 120 g on both 80 and 800 ms supports from all fitting, preprocessing, target updates, tuning, calibration and readout. Use other gaps (7.6 and 8.2 mm) and the intermediate 67.5 g condition to expose factors separately. Partition families by reset ancestry. Forecast from 18 other-pair walks at 50 Hz per query, command and horizon, with zero target transitions. Verify [reference supports](https://github.com/CLMNTGQ/Demiurge/blob/main/nextstep.md) first.

### 28 December · repeat across starts

[Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/CONTACT.md) records no material contact for command 5 in 54 walks across all three exposed starts. Command 2 loads the plate but exceeds 5 mm of terminal drift in 16 of 27 comparisons. Keep the source menu fixed. Resolve trajectory divergence after contact before collecting the development bank. The [two-launch teacher average](research/intact-sadl.md) retains a higher effective rank than the forecasts. Test how much of this variation survives independent launches before attributing the difference to a failure of learning.

### 27 December · results and next decision

The work originally scheduled for 29 December and the first nine-case screen were completed early. The proposed local refinement failed. The wider simulation and study releases stay on hold.

| Evidence | Decision |
| --- | --- |
| [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/CONTACT.md) · With refreshed motor forces the full screen falls from 5/9 to 3/9 under contact refinement. In the separate reference check, command 5 never touches the plate on one exposed start. Command 2 loads it, with more than 5 mm of drift in 7/9 pairs. | Track divergence through successive support phases. Preserve the existing menu. Treat 5 as a negative material control where it misses the plate. Check 2 at both steps on all reference paths. |
| [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/centred.md) · Historical command-specific interaction R has RMSE 3.617 mm against 3.568 for zero. The actual future reader loses its advantage on another launch. Factor isolation and loss gradients passed synthetic tests only. | Establish cross-launch agreement above numerical sensitivity before screening inputs or training. Keep the primary signed effect d. |
| [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/resolution.md) · On a single engineering start, successful correction sets change in 22/60 contexts and the best score changes in nine. Revealing only material identity adds zero at both steps. | Retain all failures and ties. Count contexts where a measurement could change a useful action. Repeat with independent launches after qualification. |

The [INTACT and SADL review](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/intact-sadl.md) separates action recovery, representation geometry, prospective prediction and paid information. The historical representations vary but do not establish an advantage on R. Log geometry during future eligible training. Treat inverse prediction as a separate matched control. Only a physical improvement could support the prediction claim. Only a net benefit at fixed motion could support the decision claim.

### Completed preparation checks · original 29 December plan

| Owner | Deliverable and recipient | First check |
| --- | --- | --- |
| Démiurge | A replay specification and contact log for both study evaluators. Record mapping, force schedule, clocks, hashes, reset lineage and integration step. | On private copies of the 460–465 and 465–470 ms intervals, decompose right-sole impulse into normal and tangential components in a common frame. Keep the motor update fixed. Check left-foot load redistribution and compare with unmodified replay. |
| Physical-JEPA | A manifest audit and synthetic positive and negative controls for the prediction evaluator. | Reconcile actual factor identities and resets with the [source contract](ADR/08-isolate-source-inputs-and-audit-exposure.md). Perturb held observations and demand identical inputs. Include a shared shift with no change in relative command response. |
| Probe-or-Step | A paired scorer for the decision evaluator, first on synthetic successes and failures. | At both steps, reconstruct the eight successful-or-failed corrections for each fixed context. Cover identical, disjoint, empty and resolution-dependent success sets. Check the [packet cutoff](https://github.com/CLMNTGQ/probe-or-step/blob/main/ADR/08-isolate-the-packet-at-the-correction-boundary.md) against the simulator clock. |

Use millimetres, milliseconds and percentage points in comparison tables. Record controller and data versions separately. Keep every failure and all exposed starts. Freeze the proposed comparisons, family counts, uncertainty calculations and useful margins before collecting affected outcomes. Until the simulator qualifies, use synthetic controls or historical diagnostics only in the studies.

### 2 January · requalification after a revised candidate

**Can the local contact discrepancy explain the endpoint failures?** Compare each proposed physical repair with the unchanged reference on all three engineering starts and three surfaces. A smaller 5 ms velocity error alone is insufficient. Reproduce fixed-step replays, settle independently at 2.5 and 1.25 ms, and retain the [original checks](https://github.com/CLMNTGQ/Demiurge/blob/main/REFRESH-DESIGN.md) on support order, onset, peak compression, alignment and terminal XY. Any failed cell keeps the candidate on hold. A full pass still requires the separate branch checks and independent development starts before a change of default.

After a full pass, repeat the branch audit on the three starts at both resolutions, keeping all prefixes, continuations, goals and radii. Report endpoint differences and success-set disagreements together. The [six changed labels within tolerance](https://github.com/CLMNTGQ/Demiurge/blob/main/REFRESH.md) come from one exposed start under original force timing. They are distinct from the nine cold-start comparisons. No controller choice depends on either study's score.

### 5 January · independent scientific reviews, conditional on engineering

**Physical-JEPA.** Keep the signed fast-minus-slow forward effect at 2,400 ms as the primary physical comparison. For the load interaction Γ, subtract the light effect from the heavy effect. Require the [family-resampled lower limit](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/interaction-design.md) on cross-launch agreement minus step sensitivity to exceed zero before auditing source observability. This check needs its own matched two-load bank. A single-payload scenario cannot answer it.

For command a, define d(a,m) as signed forward travel on fast minus slow support, Γ(a) = d(a,120 g) − d(a,15 g) and R(a) = Γ(a) − mean over all eight commands of Γ. Keep d primary. Test R as the secondary mechanism measure. Require the repeatability check above for both Γ and R. If only Γ survives, stop the action-specific claim. Each family at one gap needs 128 target walks (two loads, two supports, two launches, eight commands and two integration steps), excluding sources and controls. A 16-family pilot would cost 2,048 target walks and carries no power guarantee.

Check identical source histories, masked paths and shuffled records against a training-only command template. Compare a reader of actual future sensors on the same and an independent launch with a matched projection and, when compatible, a frozen EMA target. Keep future sensors with the evaluator. If only same-launch reading succeeds, investigate start-specific variability. If the cross-launch raw signal survives but the target loses it, prioritize a target ablation. If the target retains it but source-only forecasts fail, test source ambiguity and the predictor separately. The [historical exports](research/interaction.md) cannot certify a new split or a new clock.

**Probe-or-Step.** For a fixed launch and equal prior, a perfect floor label adds 50 points exactly when both floors admit a successful correction and the sets are disjoint. This diagnostic concerns the identity channel alone. It leaves open information about the launch. Check all contexts before fitting any new policy. Report how often the conclusion changes with resolution.

For each frozen policy, bound success at each paired case by the minimum and maximum across the two steps. The conservative lower gain is the mean of the paid lower outcome minus the free upper outcome, less the fee once. Reverse the extrema for the upper gain. These are sensitivity bounds over the recorded alternatives, separate from sampling uncertainty. If even the upper gain fails, stop that comparison. If the sign is unresolved, return the disagreements to engineering. Require stable success sets before interpreting a purchase.

Only then test the 1,000 ms packet, masking and shuffled corrections at fixed motion, preserving gait feedback and the uninterrupted option. Report net gain, regret and calibration by family block and goal. Require a gain robust to both controls and repeated across goals. Preserve the [archive result and prices](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/price_intervals.md). The [A1 draft](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/A1.md) separately compares prior-dependent and price-only purchase on identical motion.

### 12 January · decide separately

- **Prediction.** Proceed only with stable, observable effects. Compare zero, an action template, bilinear and kernel regression, fitted mechanics, matched supervised XY and interaction prediction, ordinary and paired JEPA. Match evidence, supervision and compute. Select competitors on tuning families only.
- **One candidate ablation.** Keep the [proposed alignment test](research/centred-alignment-proposal.md) conditional. Preserve ordinary JEPA prediction and collapse controls. On training rectangles only, form R in latent coordinates from actual futures. Align online contrasts on one launch with detached EMA contrasts on another by normalized inner product, then reverse roles. Test shuffled commands, equal weighting and contrast collapse. Swapping equally weighted detached targets alone leaves the squared loss and gradient unchanged for a shared prediction. The synthetic check passed. A comparison on qualified physical data remains open.
- **Evidence threshold.** Freeze useful margins for d and R above numerical uncertainty, an ordinary XY degradation limit and a sample size before evaluation. Target 90% joint power and 5% family-wise error. Resample independent families and paired fits. Require simultaneous lower bounds above both margins against the strongest matched alternatives, improvement over ordinary JEPA on R and protected XY. If precision is inadequate, report uncertainty. Reserve fresh families and a second physical regime for independent confirmation.
- **Decision.** Continue the information claim only where a fixed-motion disclosure changes a useful choice after cost. If the arc still wins without the packet, report the value of the movement separately from any incremental gain from reading. Preserve unresolved cases and negative results.
- **Integration.** Each study can advance independently. Consider forecast exchange only after both pass and the exact action sequences and horizons agree. Constant-command predictions cannot stand in for switched commands. No confirmation families, hardware run or paper submission are opened by this proposal.

## Historical decision after the engineering and archive checks

The 29 December and 2 January work packages were reviewed early on 27 December. The conditional pilot planned for 5 January stays on hold. The scripts and checks below ran on development data. No new neural model was trained, no confirmation data opened and no deployment or forecast exchange enabled.

| Owner | Completed check | Result and action |
| --- | --- | --- |
| [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/REFRESH.md) | Compare two force sampling schedules across three starts and three surfaces. Audit fixed-material histories and success sets. | Refresh raises the number of complete passes from 2/9 to 5/9. Four endpoints still fail. Six of 300 binary labels change even among branches within 5 mm. Keep the packs with the evaluator. |
| [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/interaction.md) | Restrict source access. Evaluate a load-by-floor interaction using five frozen exports, the target reader, matched controls and a launch exchange. | At 1,600 ms the predicted interaction has 3.902 mm RMSE against 3.843 for zero. The actual future reader reaches 2.975 only with the same launch and 4.846 after swapping launches. Stop this predictor claim. |
| [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/price_intervals.md) | Compute the entire 0 to 10 point price range, controlling for motion, masked readings, shuffled decisions and free alternatives. | Of 720 queries, two have pooled intervals. The selector declines both. None repeats in both blocks at a common price. Freeze the menu and price grid. |

The two studies use previously exposed families 320 to 351 under the historical motor mapping. The simulator used the corrected mapping and separate engineering starts. The 60 + 20 historical decision clock and 50 + 70 crossing clock cannot be pooled. The clock and access tests on future study interfaces use synthetic controls.

### What would change the decision?

1. **Engineering.** The [5 ms replay](https://github.com/CLMNTGQ/Demiurge/blob/main/INTERVAL.md) implicates approach contact before the target engages. Separate normal and tangential effects in private branches. Test any repair with independent settling and the original onset, order, compression, alignment and endpoint limits. Check downstream label stability separately. Keep every failure visible.
2. **Prediction.** After a simulator pass, run the [pre-pilot checks](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/sweep/pilot_contract.py) on a versioned development manifest. Demand a repeatable signed interaction above step sensitivity. Audit 50 Hz source observability and what the target reader retains across launches. Fix useful margins and ordinary-trajectory tolerances before any training experiment. Never expose a target-pair transition.
3. **Decision.** First require stable successful correction sets at both resolutions. At fixed motion, compare revealing the 50 × 20 packet at 1,000 ms with masking and shuffling it. Keep the free uninterrupted command and charge once. A profitable information claim requires repeated gains across multiple targets. Keep the separate A1 primary unchanged.
4. **Transfer.** Revisit only if the predictor beats simpler matched models and the decision independently requires information. Require the exact command sequences and horizons at the interface. Success on either question alone can stand independently.

---

## Previous cycle evidence · 26 and 27 December

## First address the motor model

The [motor audit](sweep/MOTOR-AUDIT.md) found a joint ID versus velocity-coordinate mismatch in the pinned controller. The archived runs reproduce, yet changing this one lookup altered all 16 sampled packets and moved endpoints by 1.73 to 30.89 mm. The studies below evaluate the original two-tile simulator. Treat conclusions as conditional on that version. A reproducible archive cannot establish physical validity.

| Workstream | Completed on development data | Decision |
| --- | --- | --- |
| [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/FRICTION-INDEX.md) | The new adapter assigns friction to the correct actuator. Cold-start drift is 4.947, 11.904 and 20.321 mm on rigid, fast and slow supports. On the rigid surface the first two contact times still differ by up to 37.5 ms. | Use the corrected mapping for engineering. Retain the old mapping for replay. All three surfaces remain on hold. |
| [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/switch.md) | At 1,600 ms, the corrected predictor misses zero on sensor error. A post hoc scale improves it to 0.89130, behind calibrated direct regression at 0.88738. Removing the predictor term yields 0.89128. | Stop this correction. Keep the learned target, direct control and all five model exports for diagnosis. |
| [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/switch.md) | With three options, the fitted selector gains 2.055 net points over its free choice. The reading adds 0.067 points at fixed choices. All 68 paid choices remain beneficial with the packet masked. | Retain the uninterrupted option. The movement accounts for most of the gain. No learned forecast is required by these results. |

## Follow-up checks · 27 December

- [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/APPROACH.md) reproduced the contact comparison from shared states at 400 and 460 ms. At 460 ms all six pairs agree on whether early right support occurs. Three endpoints still exceed 5 mm of drift, including both slow-plate starts.
- [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/body.md) compared one fitted rule across payloads. The simulated effect repeats between launches. The paired intervals for the added body history include zero. The corrected JEPA fails the predictor-specific criterion.
- [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/break_even.md) compared masked and shuffled corrections at fixed motion and price. At five points none of the 720 pooled queries cross the profitability threshold. At ten points one unselected query crosses it. No change repeats in both blocks at any tested price.

---

## Historical plan · 23 December 2026

The following records the earlier design, including limitations superseded by the new replay.

**23 December 2026 · Development only · Confirmation inactive**

[Study 01 · Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/paper/main.pdf) tests the ability to predict a new combination of payload and floor without observing it. [Study 02 · Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf) tests whether the expected benefit of an exploratory maneuver justifies its price. Read in that order. Both use the same simulation grid. Each runs independently.

[Local design](sweep/DESIGN.md) · [Local replay and evidence](sweep/README.md) · [All 576 comparisons](sweep/results/joint.csv) · [ADR](ADR/README.md) · [AIDR](AIDR/README.md)

## Decision · Learn what a contact changes about the next action

A robot can recognize the floor and still choose the wrong correction. Our proposed test is to forecast how a contact changes the difference between two possible continuations. A model must distinguish a displacement common to all actions from a change that favors one action. We will also test whether its evidence survives a new launch and a change of integration step. This is an exploratory direction. No projection, metric or action subset replaces either study's original criteria.

| Project | Verified progress | Failure or limit |
| --- | --- | --- |
| [Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/ACTION-DRIFT.md) | All 96 branches replayed in both orders. | The change between surfaces in the XY action difference has 7.336 mm RMS signal and 6.903 mm step sensitivity. One launch only. |
| [Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/response.md) | The repeatable residual lowers latent RMSE by 6.98% over the frozen JEPA on the signed floor effect. | At 4.004 mm, it trails a variance filter at 3.990 and direct regression with the same kernel at 3.512. No claim of physical superiority. |
| [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/reveal.md) | Two well-chosen corrections can recover 320 of 329 extra successes after the arc when all outcomes are known. | The oracle's best five-goal mean gain is 2.8125 points. Nine rows need more than two corrections. Privileged partitions do not establish an observable signal. |

## Next experiments and decisions

Dates below are proposed review dates in Paris. No unattended jobs are scheduled. Work can proceed on separate diagnostics. A shared forecast experiment requires a validated simulator and an independently supported use for new information.

1. **24 December · Démiurge, reviewed by Probe-or-Step.** Reuse the six one-second states. Compare each action difference at the first new loaded support and at a common elapsed time. Apply the existing force rule, retain the original clock and count missing events or wrong-foot matches as failures. Deliver a paired timing and drift table. If the forward sign and magnitude check fails to improve, retire event timing as the simple explanation. Require an identified repair, the original independently settled 5 mm screen and replication on other development launches before releasing labels.
2. **26 December · Physical-JEPA, reviewed by Démiurge.** Specify the sensor coordinates and timing of a future observation after a common prefix and two suffixes. First check whether the archived sensor stream contains that observation. Current traces cover uninterrupted commands only. Build an estimator on eligible source families or record the data gap. Compare a repeatable latent correction to equal-rank variance, unfiltered correction, a direct sensor forecast, a simple physical predictor and zero change. Stop if it only wins inside its own embedding or degrades the original XY check. No target-pair walks at inference. Keep every seed and command.
3. **28 December · Probe-or-Step, reviewed by Physical-JEPA.** The first [packet comparison](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/packet.md) ran ahead of the proposed review. Stop nearest-neighbor retrieval. After the arc it rescued 76 failures but destroyed 82 successes. Review whether the switch itself is predictable, first for an unchanged motion and then a fallback. Keep a single pair per public context, prior-only and shuffled controls, fixed price comparisons and all harmful switches. The old 60 + 20 packet is invalid at tick 50. Any new coupled experiment must produce legal measurements by that earlier time.
4. **29 December · Director's review.** Reconcile the three outcomes using the same units and branch definitions. No transfer from the current eight constant forecasts to the 14 unrepresented command switches. If the numerical gate remains closed, keep simulator diagnosis and archive studies separate. If the signal is transferable but the decision value stays negligible, keep a prediction study only. No independent families are reserved.

## What led to this decision

[Matched-step replays](https://github.com/CLMNTGQ/Demiurge/blob/main/FORK-DRIFT.md) · [Linear reading of a second launch](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/readout.md) · [Shared shift and action gaps](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/action-contrasts.md) · [Tolerance sensitivity](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/radius_robustness.md)

## Completed work

| Step | Evidence | Decision |
| --- | --- | --- |
| 0. Historical record | [Original forecast](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/results/microduck/paired.csv) and [prior decision studies](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/appendix.md) | Keep the 5% energy criterion, A1 draft primary and failed pilots. |
| 1A. Forecast audit | [True-future projection](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/projection-audit.md) | Both projection and prediction attenuate the floor response. |
| 1B. Correction window | [Extra 100 ms](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/correction_window.md) | Only 2/32 starts permit disjoint corrections. The fitted rule gains zero at that duration. |
| Shared sweep | [Physical controls](sweep/results/physical.csv) | Exact replay passes. Repeat variation does not erase every paired effect. Revealing the tile changes fixed-command success by at most 0.469 points on the goal-averaged grid. |
| 2A development | [Learned sensor JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/jepa-architecture.md) | The trained paired JEPA does not reliably beat zero change. Retain the direct endpoint control. The broader [2A protocol](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/2a-jepa-protocol.md) remains a proposal. |
| Decision diagnostic | [Net gain and regret](https://github.com/CLMNTGQ/probe-or-step/blob/main/sweep/results/summary.csv) | Even without a price, the arc loses to a fitted fixed command in every goal-averaged setting. No joint cell qualifies. |

## Review of the first coordinated cycle

[Original estimates and tasks](https://github.com/CLMNTGQ/Physical-JEPA/blob/cfdd6133a045cd4141b0e3ca77e0fb614377aaa9/nextstep.md) · [Crossing evidence](https://github.com/CLMNTGQ/Demiurge/blob/main/CROSSING.md) · [Forecast diagnosis](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/research/paired-replay.md) · [Decision diagnosis](https://github.com/CLMNTGQ/probe-or-step/blob/main/revision/decision_boundary.md)

The six shared banks, four common modules and five shared evidence tables match byte for byte. On Linux x86-64, Python 3.12.16 and NumPy 2.3.5, the two archives reproduced independently. The frozen JEPA replay used PyTorch 2.8.0 CPU. All families in the existing sweep were exposed previously.

| Question | Evidence | Decision |
| --- | --- | --- |
| Can the new plate serve as ground truth? | A single launch produced two loaded supports on all nine main crossings. With 2.5 vs 1.25 ms physics steps, terminal drift ranged from 12.99 to 24.29 mm. The tolerance was 5 mm. | Keep these traces for simulator diagnosis only. |
| Is forecast error just attenuation? | Across all 32 historical evaluation families, the JEPA misses even with answer-informed gains per command (3.983 mm vs 3.744 for unadjusted direct XY). The reader given the actual future reaches 4.036 mm. | Investigate target information and readout quality before increasing predictor capacity. |
| Can knowing the floor repay a fee? | At fixed historical arc and start, 88 of 46,080 dependent comparisons have nonempty disjoint success sets. Maximum mean value across 144 goal-averaged cells is 1.5625 points. | Preserve the negative result. Do not select goals after inspecting the grid. |

## Tests proposed on 22 December · historical plan

1. **Démiurge.** Localise lateral drift on rigid ground using snapshots before contact and at tick 50. The [matched-launch study](https://github.com/CLMNTGQ/Demiurge/blob/main/REFINEMENT.md) reduced drift on the original step pair but showed nonmonotone sensitivity. Keep the end-to-end rule.
2. **Physical-JEPA.** Compare matched readers on raw future sensors and frozen target codes on separate development families. Score repeatable signed effects across launches and ordinary trajectory error. Keep actual futures strictly inside the evaluator.
3. **Probe-or-Step.** The direct, pivot and wait prefixes contact the plate in the first second on one launch. Once the simulator passes, enumerate reachable corrections at the same start across both plates before fitting a rule. Require measurable packet value over the best free option, calibration around zero and improvement over a fitted uninterrupted command.

## What stays on hold

- **Forecast transfer.** The current exchange is simulator state conventions and evidence tables only. A predictive handoff would require both a separately demonstrated forecasting benefit and a decision that needs it. Never give a Study 01 predictor query-pair histories.
- **Confirmation.** Exclude all used families, settings chosen by inspection and pilot exposures. Establish independent splits, worthwhile margins and statistical power in a separate design before opening outcomes. No confirmation families have been assigned or reserved in this sweep.
- **Physical work.** Zero hardware trials. A later feasibility study could measure timing and repeatability. No powered robot comparison, second dynamics family, registration or submission is scheduled.

[Previous Study 01 plan](https://github.com/CLMNTGQ/Physical-JEPA/blob/6fb7d1cac38832045ac24f5a7b325fd9bdfb921b/nextstep.md) · [Previous Study 02 plan](https://github.com/CLMNTGQ/probe-or-step/blob/c84a85ab2effe4be432a15f3c1e5901ae7c41bec/nextstep.md)
