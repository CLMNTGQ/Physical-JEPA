# Capsule-JEPA research plan

31 December 2026 · Development proposal following [70f4910](https://github.com/CLMNTGQ/Physical-JEPA/commit/70f49106a67d5f0ed0eb2f15c0dcab3acb4ba75c) · [Architecture note](Capsule-JEPA.pdf) · [Evidence boundary](../../AIDR/10-seal-messages-before-recombination.md)

**Can an object decide what to remember before it knows its partner or the command?** The proposed paper should explain when a conditional bit helps, when a simpler rule suffices and whether the same mechanism improves the prediction of a physical interaction.

| Proposed review | Decision | Evidence to bring |
| --- | --- | --- |
| 5 January 2027 | How many signs should guide the last bit? | A loss identity, a counterexample and one set of messages reused across three commands |
| 12 January | Does the method survive a different predictor? | Five further fits, the coordinate sensitivity analysis and separate scores for transferring the rule unchanged |
| 19 January | Is the 16-bit architecture ready for a sensor study? | An observation and rank audit, a costed model comparison and a go or stop recommendation |

These are review dates. No experiment, simulation or training job is scheduled. If a comparison fails, record its scope at the next review. Do not select a new primary from the failed panel.

## What motivates the next test?

The [earlier calibration](adaptive/DESIGN.md) selected new tables for each fold. The [pair exclusion test](adaptive/STRESS.md) also varied the calibration with speed. Within a fold the writer saw only its own object. We still need to demonstrate that **one frozen rule** preserves responses to several later commands.

| Pooled error in model mm at 200 ms | Fixed choice | One prefix sign or a constant | Four prefix signs | Reduction over one sign |
| --- | ---: | ---: | ---: | ---: |
| [Held radius and speed](adaptive/results.json) | 0.19611 | 0.17288 | 0.16715 | 3.32% |
| [Held pairs and speed](adaptive/stress.json) | 0.16681 | 0.15633 | 0.15346 | 1.83% |

The one-sign scores come from the [follow-up data](adaptive/stress.json) in both rows. The fixed control had 36 choices in the first row and four in the second. Gains use unrounded pooled errors. On the second row, 8.00% against the fixed control leaves only 1.83% against the simpler adaptive rule. The current [optimality certificate](adaptive/optimality.py) concerns balanced scalar calibration partitions. All of these grids reuse one exposed network. The physical [body substitution failure](../README.md) remains open.

## 1 · What makes a conditional bit useful?

### Mathematical target

Hold the other writer fixed. Center the response table across supports within each complete rectangle. Let $c_{hj}$ be the conditional mean squared projection residual in prefix $h$ when retaining sign $j$ in $\{5,6\}$. Use the same centering and block reader as in the [derivation](Capsule-JEPA.pdf). Let $w_h$ be the prefix frequency and $m_h=c_{h5}-c_{h6}$. The first target for proof and independent verification is

$$
\underbrace{\min_j\sum_h w_h c_{hj}-\sum_h w_h\min_j c_{hj}}_{\text{advantage of a switch in squared loss}}
=\frac{\sum_h w_h |m_h|-\left|\sum_h w_h m_h\right|}{2}.
$$

This predicts a benefit only if different prefixes strictly prefer opposite signs. On a new distribution the cost of retaining the wrong sign is the sum of $w_h |m_h|$ over mistaken prefixes using the **new** weights and margins. Derive when a bound on the change of each margin certifies that a learned choice survives. Report an inconclusive bound as such.

Check the identities by enumeration on small tables, including ties, a reversal and a case where both independent decisions together are suboptimal. When both writers change, isolate the overlap term $\lVert (I-P)T(I-Q)\rVert_F^2$ for the two averaging projections and the centered table. Adding two one-sided gains can count the same residual twice. Keep the four-completion proof separate from the single-call reader. Compare the scope with [co-clustering](https://theoryofcomputing.org/articles/v008a026/) and [functional quantization](https://arxiv.org/abs/0811.3617) before claiming priority.

### First comparison to implement

1. **Calibrate once.** Use the [pilot](../shared.npz) with its original first four signs. Group objects by the parity of the number of positive signs in the prefix. Fit on pairs with equal parity, radii 0.5 and 2, and speeds 0.24 and 0.42 m/s. Freeze one policy per role and method. Record calibration indices, policy bytes and every message before scoring.
2. **Reuse every byte.** Score opposite-parity pairs at all three radii and all three speeds, including 0.60 m/s. The four compatible completions must stay outside calibration. Radius is a shared reader setting. A writer receives six signs only. Mask held entries and verify that the fitted policies are byte-identical. Reverse parity in a separately reported sensitivity check. Keep radius 1 at 0.60 m/s visible because both earlier reversals occurred there.
3. **Compare like with like.** Use five active bits per role. Compare the old fixed choice, a fixed choice that can also send the parity of the last two signs, the [one-sign rule](adaptive/stress.py) and independent scalar switches. Include joint scalar, trajectory and embedding fits as diagnostics. For a fixed prefix, the two signs and their parity exhaust the three balanced ways to split four inputs into two unlabeled pairs. Fit the four and nine fixed control pairs by minimum scalar loss on calibration. Use the existing 100 pairs of one-sign rules. Resolve equal costs in lexicographic order. Report body-only and support-only adaptation.
4. **Read and score.** The primary reader averages four completions. Repeat with one pass on mean inputs. Report active and padded bits, packed policy size, model size and network calls separately. Two four-sign tables cost four shared bytes. The two one-sign rules can be indexed in one shared byte. For each scored rectangle compute the RMSE of the signed support change at 200 ms against the frozen predictor. Pool squared errors equally across both rectangles and the nine cells before taking the square root. Also report the double change under body replacement, signed trajectory RMSE and worst absolute signed error.

**Proposed decision.** A candidate must lower pooled primary RMSE by at least 5% and win at least seven of nine cells against each fixed control. Among qualifying candidates, retain four-sign routing only if it also clears both thresholds against the one-sign rule. Otherwise use the one-sign rule if it qualifies. Require the same decision with the single-call reader. Compare double-change RMSE against both fixed controls. If either is better, withhold the interaction claim. If no adaptive rule qualifies, retain fixed encoding, document the limiting margins and stop the adaptive transfer branch. Count only strict wins beyond $10^{-10}$ model mm. The cells overlap and the thresholds are engineering choices for this new test.

## 2 · Does the method survive a different predictor?

**Coordinate dependence.** For a full switch table, permuting the four prefix positions relabels entries. Swapping the two remaining signs complements the switches. Test both identities as software invariants. The substantive choice is which two signs compete, giving $\binom{6}{2}=15$ choices per role and 225 pairs. Run this sensitivity analysis on the original nine [complete-grid folds](adaptive/DESIGN.md), with all policies recalibrated on their permitted cells. Report all choices, the median and worst loss, the original choice and the distribution of gains over the matched fixed rule. Keep the 36 unrestricted global omissions as a reference. Changing the prefix changes the parity split, so this analysis cannot replace the first comparison. Do not select a winning order from scored cells. If the median gain is zero or negative, restrict the conclusion to the specified axes even if other tests pass.

**Available fits.** The [checkpoint inventory](checkpoints.csv) records the file digests of the local replay, including the pilot, five additional difference-loss JEPA fits and 30 controls. The 144 training log entries match the [published log](../../mode_test/results/training.csv). The common encoder and predictor weights of seed 1801 agree with the portable bundle. Only that bundle includes its calibrated reader and codec in the repository. The other checkpoints are temporary replay files. These are repeated fits on the same development data.

- Check the digests before using the weights. Recover each missing affine reader and input basis from the original training split only. The existing [loader](../../mode_test/learner.py) calls [training()](../../mode_test/experiment.py), which integrates trajectories. Use a verified cache if available. Otherwise list a single deterministic regeneration of the original training arrays as a dependency for review. Verify the reconstruction against the stored 1801 reader and codec before proceeding. Avoid the full replay, new draws and evaluation outcomes. If inputs are unavailable or verification fails, report transfer as untested.
- For a uniform comparison, build a **separate six-axis grid** on every fit including 1801. Use the leading six principal coordinates per role from training, scaled by their training standard deviations before any 32-bit quantization. Orient each axis by making the training projection of largest absolute magnitude positive, breaking ties by record order. Check rank, near ties and alignment on matched training records. Report the 1801 change of grid separately. Never silently substitute this grid for the pilot.
- **Method transfer.** For seeds 1802–1806 repeat the first comparison with the selected writer class and the same permitted calibration per seed. **Policy transfer.** Separately apply the two masks from the new 1801 grid unchanged, without target-fit policy calibration. For that comparison transfer the reference policies unchanged too. Basis construction remains specific to each fit. Report sensitivity to sign alignment. An unstable basis prevents interpretation of mask reuse.
- For each claim separately, require the relevant first-review criteria on at least four of five additional fits and at least 5% lower pooled primary RMSE against the required alternatives, weighting fits equally in squared error. Show every seed, including failures. Failure of unchanged masks permits a claim about refitting the method only if that test passes. Failure of the method ends the generalization claim.

Repeat the method comparison on ordinary JEPA, fixed-teacher and direct models as controls, keeping the signed-only model at 200 ms. Each model supplies its own reference outputs. Comparing those errors across models cannot rank physical accuracy. If the effect appears equally on direct predictors, describe a general coding mechanism. Reserve any learned-target claim for matched physical outcomes.

## 3 · Is a 16-bit sensor experiment justified?

Prepare this design while the first two questions are resolved. Keep sensor fitting and physical collection on hold.

| Question | Required evidence before training | If it fails |
| --- | --- | --- |
| Can the measurements resolve the effect? | Specify legal reference histories, matched objects, independent resets and a noise model. Extend the [gain example](adaptive/rig.py) to the measured nuisance variables. Apply the [ambiguity bound](../../AIDR/03-bound-what-identical-histories-can-reveal.md) against the proposed physical tolerance. | Improve the reference observation or narrow the physical claim. More bits cannot recover missing evidence. |
| Can the design identify the interaction? | Compare the existing 2,304 pairs with zero cycles per command to the [proposed 574 rectangles](checks.json) at the same pair budget. Account for 1,148 fewer distinct supports. On frozen features check target-contrast coverage, small singular values and noise amplification. Repeat on learned features before interpreting any fitted model. | Change the crossing design or reduce interaction width. A cycle count alone cannot guarantee identification. |
| Does the writer add anything to a learned head? | Specify a two-by-two comparison. Cross an ordinary learned 16-bit writer and a [17-logit writer that sends 16 bits](adaptive/conditional.py) with a raw bilinear opening and a [projected quadratic opening](model.py). Include a parameter- and compute-matched nonlinear reader. For the conditional writer fit the switch to training profiles only, freeze it and track drift of the prefix signs. Never copy the pilot masks into sensor axes. | Keep the simplest writer or opening that explains the gain. Attribute each effect separately. |

**Learning hypothesis.** A learned future representation may identify which sign matters across commands even when a single endpoint favors the wrong sign. Test this within the same trained encoder before changing the opening. Start from the same frozen candidate logits. Use only training partners to estimate prefix costs from the EMA target, a fixed target, the full trajectory or the signed endpoint. Use a fixed choice on unsupported prefixes and report their frequency. Score each policy on the same held interactions. A trajectory tie rules out attributing the result to the learned target.

The later physical protocol must fix the two development blocks, object splits, command list, noise tolerances, paired analysis and resource limits before scoring. Preserve the signed effect at 200 ms and its change under body replacement. Include the full trajectory, direct signed training, kernels, the ratio and curve controls, ordinary JEPA, a fixed teacher and the learned EMA target. Fit physical readers after freezing. Rank the known-law solver separately. The [standing physical comparison](../../nextstep.md#next-decisions) and [teacher controls](../../AIDR/09-compare-signed-and-frozen-targets.md) still apply.

**Decision for the paper.** A stable last bit would support a result on finite predictive memory. A learned JEPA contribution additionally requires better physical predictions than the strongest matched alternatives. If the simpler rule wins, report that boundary and use it in the next design. Robot transfer, confirmation families and the original manuscript remain outside this plan.
