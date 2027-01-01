# Does observing the artifact before writing save a bit?

1 January 2027 · Finite development protocol. Freeze before any P1 fit. The [mathematical check](boundary.json) and [input audit](inputs.json) precede training. Keep [the original evidence boundary](../../../AIDR/10-seal-messages-before-recombination.md). No robot, sensor fitting campaign, confirmation set or physical units.

## Prediction and alternatives

Choose three bits for each object before its new partner, command or downstream query is known. A global choice of which local coordinate to omit is learned per role during calibration. A JEPA might use interaction geometry to select a good code when bounded noise leaves several plausible choices. A linear cancellation followed by a simple deletion rule could solve the entire task. The study distinguishes the value of measurements, the constraint on the writer and the value of the learned target.

## P0 · limits before fitting

Use two common binary factors and one active factor among two candidates. Both roles have all 16 profiles. The active index is an environment property shared by all interactions. With candidate gain one, the full-product worst double-change error at eight messages per role is zero if the index is known before writing and one if it is revealed only at opening. With sixteen messages it is zero even for late revelation. When never revealed, the sixteen-message minimax error is $1/\sqrt{2}$. These are deterministic, worst-case statements for known templates. They do not predict the test score of a trained model.

The [separate input check](audit_inputs.py) uses the [two-cut radius](../reliability/robust.py) on fresh noisy points and continuously distributed controls. The following three-bit experiment explicitly assumes four readable local binary channels. It does not infer a general sensor representation.

## P1 · design and evidence

Use [worlds.py](worlds.py) unchanged. Six fresh seeds 36101–36106 randomize channel orders independently between roles, a common orthogonal embedding of the eight outputs, and bounded measurement errors. Use the same draws across the two possible laws, two input conditions and two noise levels. Each object supplies four binary channels perturbed by at most 0.04, recovered by thresholding at 0.5. Eight profiles per role appear in calibration and the other eight only at test time.

At the 64 calibration pairs observe two responses at each of three commands $-1,0,1$. For the common coordinates use $(1.6-0.1q)x_1u_1$ and $(1.4+0.1q)x_2u_2$. The remaining two channels have gain $1+0.2q$. Either the third or the fourth is active. The inactive channel appears as a persistent artifact. Before the common rotation its gain is multiplied by one on the first observation and by $c$ on the second. Use $c=1$ for an unchanged repeat and $c=0.5$ for the intervention. The setting is observed. Indices of the true channels, rotation, clean signal and outcome labels are hidden from fitting. Each error vector has norm $\epsilon$ equal to 0.02 or 0.16 with random direction.

When the observations are $V_1,V_c$, use $Y=(V_c-cV_1)/(1-c)$ and $\delta=(1+|c|)\epsilon/|1-c|$ as a clean response estimate and its error bound. With an unchanged repeat use their mean, report the ambiguity and disable the clean-signal constraint. The same setting and observations are available to all arms.

Reserve all interactions involving any new profile. Seal predictions for the two layouts in [worlds.py](worlds.py) at commands $-0.5,0.5$. Each layout has two four-by-four blocks, either disjoint in both roles or sharing bodies. One active product per block is nonzero. The same fitted model is reused in both layouts. The 48 panels are dependent views of six draws.

## Architecture and fixed cost

There are four ways to drop one bit per role and sixteen pairs of choices. The two writers send only the three retained bits, packed in one byte per role. One shared two-bit omission index per role is paid separately. Every prediction uses the same training-only ridge fit on tensor products of [one, four bits] in each role, penalty 0.01 at each knot, with linear interpolation. At opening replace a dropped coordinate by its training mean. All arms for a panel share the exact coefficients and means. Compare against a diagnostic retaining all four coordinates. No access to clean query targets or to the partner during writing.

Use a training-only JEPA to rank these sixteen hard alternatives. The input of a shared 8–32–8 GELU encoder is the concatenation of the two independently coded vectors in signed coordinates, with zero in each missing position. A 9–32–8 GELU predictor receives the embedding and command. A detached target encoder sees the recovered response, centered and scaled using the calibration responses, with its outputs centered and scaled again by one RMS. Update its weights by EMA with decay 0.98. Every update uses all sixteen alternatives equally. No continuous relaxation or inference-time ensemble. Use CPU float64, initialization seed 500000 plus the world seed, Adam for 96 updates at 0.003 with default moments, clip gradient norm at five.

Minimize mean squared embedding residual plus its double-centered mean square and 0.05 times [the unit spread hinge](../model.py) on context embeddings. Compute the candidate energies after training without the common spread term. In the signed-only arm use mean squared residual after subtracting the support mean per body. The edge-only arm omits the interaction term. All controls share the predictor and initialization. Record target rank and scale. The hard rate constraint replaces a tunable memory penalty.

For each choice, find the largest norm of an observed double change forced to zero by identical messages on either side. Its excess above $4\delta$, truncated at zero, is a lower bound on the worst clean calibration error. **Primary method** minimizes the paired EMA energy among choices with zero lower bound. If none qualify retain the minimum lower bound, then use energy. With no valid separation all choices remain eligible. The measured constraint is an explicit direct path. It can eliminate all freedom for the JEPA. Use the first index at ties within $10^{-9}$.

Controls include unguarded paired EMA, guarded and unguarded unpaired EMA, frozen targets, direct vectors and signed-only prediction. Also compare the minimum raw collision score, the minimum root sum of squares of omitted mixed ridge coefficients with and without cancellation, and a rule retaining both high-frequency candidate attributes while dropping one common attribute per role chosen by the mixed ridge criterion. Include the same ridge rule among eligible choices. Keep all methods and the uncompressed diagnostic.

## Decision

Commit all fitted choices, bytes, stage diagnostics, reader coefficients and predictions by digest before opening any clean query. Verify every record before scoring. Report exact active-coordinate retention per role and jointly. In each layout report the mean of the per-panel maximum vector interaction error over both commands and blocks, the maxima by block, pooled signed support RMSE, the mean maximum absolute error on the active rare channel for nonzero contrasts and the fraction retaining less than half the true signed amplitude. The inverse output rotation and true index are available only in the scoring code.

- For the evidence comparison use matched pairs of laws and draws. Compare repeat and change under each method. A gain under direct selection belongs to acquisition and cancellation.
- For a learned-target claim at $c=0.5$, require strictly lower primary error than the best other three-bit method with no increase on either block, signed support RMSE or either rare metric in each layout and at **both** noise levels. Require a changed choice and a win against the guarded direct, frozen and ridge rules. Keep the $10^{-9}$ tolerance. If the admissible choice is unique, assign no credit to learning. Report the higher-noise comparison separately even if the primary claim fails.
- Keep the two laws, block views and contrasts paired. No significance claim, threshold adjustment, alternate primary or assertion of real-world advantage.
