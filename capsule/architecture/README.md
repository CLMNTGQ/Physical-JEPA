# Capsule-JEPA

**Write each object once. Open it with a partner and a command chosen later.** A body moves on a reference support. A support moves under a reference body. Can two short messages predict the first movement of their unseen combination?

[Architecture note and proofs (PDF)](Capsule-JEPA.pdf) · [Source](Capsule-JEPA.tex) · [PyTorch](model.py) · [Mathematics](graph.py) · [Results](transfer.json) · [Reproduce](#reproduce)

**[What should a three-bit capsule compute?](composition/Capsule-JEPA-Composition.pdf)** In a finite four-reading model, storing a relation between two readings preserves interactions lost by every raw deletion. A small explicit dictionary solves the clean prediction test. A separate diagnostic shows how a nonlinear target can make a fourth bit necessary. After removing additive effects first, seven local features recover the corrected target from three bits on a complete uniform sign product. [Proofs, PyTorch and replay](composition/README.md)

**[When does knowing what matters save a bit?](selection_law/Capsule-JEPA-Timing.pdf)** This shorter note gives the memory limit and a test for distinguishing a real interaction from a shared artifact. In a finite model the exact requirement falls from four bits to three when the law is known before writing. The linear selector matches the JEPA in 24/24 changed panels. On twelve further noisy panels we can identify a unique deletion if we require the entire response, while two or four choices can preserve all interactions. [Results and reproduction](selection_law/README.md)

**[What comes out of a capsule?](Capsule-JEPA.pdf#page=44)** The illustrated introduction on page 44 explains the writer, the prediction and the training target. Pages 45–48 show why changing the distance between objects can fail. The [repeated-measurement studies](reliability/README.md) identify a different opportunity. A writer can keep every fitted centroid and assign some new objects differently. On a synthetic test with independent noise this protects rare contrasts. Shared noise can cause the writer to protect the decoy instead. Neither learned candidate passes.

**[What should a teacher preserve?](teacher/README.md)** Pages 38–42 test the target and the writer separately. Preserving measured changes reduces the neural predictor's worst interaction error by 16.7% and 31.5% across two layouts. A simple local rule still leads. Even the best reader given the answers cannot close the five-bit gap at fixed messages. For a three-bit writer based on fitted distances, exact preservation gives the same codes as direct observations. The [stability radius](teacher/radius.json) measures how far a metric must move before a code can change on each finite population. Page 43 gives an [exact one-bit example](teacher/repeats.py) where per-coordinate weighting recovers information lost by every scalar blend.

**[What does one extra bit buy?](partial/README.md)** Pages 31–37 separate three questions. Which observed pairs identify the remaining interactions? What must the writer keep when the question comes later? Can a bilinear interaction loss teach two colliding writers? On 24 constructed tables, reusing two bits per object across two contexts forces a mean optimal worst error of 0.27638. A third bit on either side recovers both to numerical precision with twice the shared table storage. The [training term](partial/latent.py) restores gradients in a narrow diagnostic. A physical benefit remains open.

**[When is the direction determined?](evidence/README.md)** Pages 25–30 give two different guarantees. A mean model fails its checks on all tested networks. Keeping each object's hidden state consistent across comparisons determines 89.95% of interaction signs on the restricted grid, up from 57.89%. On the full grid the switch reaches 83.21% and a fixed rule reaches 83.92%. [Theorem 17](Capsule-JEPA.pdf) gives a sharp factor of two for [independent writers](evidence/pairing.py) with two objects per code on complete tables. Physical transfer remains open.

**[A conditional bit changes the reader](reuse/README.md).** Theorem 7 gives the minimum size of a fixed feature dictionary for conditional means after compression. With one switch, sending 16 bits can require 150 features for quadratic predictors. The [compiled opening](reuse/opening.py) recovers the conditional mean in one pass under explicit assumptions. See pages 12–14 for the theorem and pages 17–20 for the failed transfer and the limits of the model.

**[Which pairs reveal the interaction?](reuse/READING.md)** Theorem 11 gives a sharp stability test for two observed rectangles. On the pilot, changing which 512 packet pairs are observed restores rank from 286 to 304 for the compiled dictionary. A [reader with a shared set of products](reuse/budget.py) reduces signed RMSE by 20.39% across five further fits at comparable serialized storage. Proposition 13 explains the four reversals across 21 alternative splits. See pages 21–24.

The [adaptive writer](adaptive/README.md) chooses which of two signs to keep from a table of reference responses. Its balanced calibration optimum can be checked independently. The initial diagnostics below use the [earlier 32-bit pilot](../README.md). A [separate comparison](reuse/TRANSFER.md) covers 35 other fits. The new 16-bit sensor writers have no fitted weights.

## One operation

For each role, map its two reference traces to a signed vector $c$ of $B$ bits. Expand only when opening. Keep the signs and generate all distinct two-bit products. Two shared projections map the resulting features to width $r$. For one embedding coordinate,

$$
\phi(c)=(c_i,\ c_i c_j\ \text{for }i<j),\qquad
u_a(c)=R_a^\top\phi(c),\qquad
\widehat z_\ell=[1,u_B^\top]K_\ell(q)[1,u_S^\top]^\top .
$$

The leading ones permit separate body and support effects. A double change compares the effect of replacing a support under two different bodies. Only the mixed block survives, so the change is $(u_B-u'_B)^\top K_{\ell,\times}(q)(u_S-u'_S)$. The same identity holds for any affine physical readout. A nonlinear readout needs a separate analysis.

| Quantity | Proposed implementation |
| --- | --- |
| Evidence at writing | One object, two ordered reference traces, 25 samples each. Divide displacements in mm by 20. No partner, later command, joint transition or law label. |
| Independent memories | 16 signed bits per object, packed as 2 bytes each. A single forecast uses 4 bytes, a support comparison uses 6, a full double change uses 8. |
| Opening | 16 signs and 120 products per role, projected to 16 coordinates. The command MLP produces one 17 by 17 matrix per output coordinate. |
| Shared costs | 49,744 trainable parameters including writers and opening, compared with 45,392 for the raw signs. The EMA copy, physical reader and computation are separate from the packet budget. |
| Learning | Match 16 learned future coordinates with an EMA target. Include edge error, projected cycle error where available and a variance penalty. No training hyperparameters were selected. |

[model.py](model.py) implements `CapsuleJEPA.quadratic()` and the raw control `CapsuleJEPA()`. Use `seal(role, histories)` on one role at a time. The only inputs to `predict` are the paired byte tensors and an $N\times1$ command tensor in m/s. `losses` returns separate terms at a **single command**. Build a cycle basis on those exact ordered edges. A missing term on a forest returns `None`. Call `update_teacher` after an optimizer step. This prototype has no physical reader trained on the new embeddings.

## Three mathematical checks

1. **Which part lost the signal?** On a complete grid, independent uniform double changes remove row and column effects. The squared error splits exactly into losses from collisions in the writer, restrictions in the opening and poor fitting within that opening. With two bits and four possible states per object, matching equal states by $4I-\mathbf1\mathbf1^\top$ has minimum squared swap error 4 under a raw bilinear opening. Adding one product per role reduces it to zero. This uses a third feature. Compressing back to width two cannot solve the example.
2. **Can these observations identify this particular interaction?** With features fixed, remove unrestricted object main effects from the design by projecting onto graph cycles. The contrast is supported exactly when its direction lies in the resulting row space. [graph.py](graph.py) returns minimum-norm weights, an invisible coefficient direction, or a vacuous contrast. The numerical tolerance defaults to $10^{-10}$. Report small singular values and sensitivity, even when rank passes.
3. **Is the estimate stable?** With full grids, a width of 16 requires at least 17 objects per role to recover every mixed coefficient. Centered features on each side must span all 16 directions. On raw signs, two full-rank designs give worst-case amplification factors of 272 and 2 for the all-sign change under a fixed total error bound. Those designs cost 289 and 1,024 pairs. Realized codes and projected features must be checked afresh.

The [training manifest](../../mode_test/experiment.py) produces 2,304 distinct supervised pairs per command and **zero independent cycles**. Each support appears once. This permits purely additive interpolation if every object has a free effect. A restricted neural or physical model can still generalize. The [manifest audit](checks.json) also describes a hypothetical 574-rectangle design at the same edge count but with 1,148 fewer distinct supports. No replacement data were generated.

## What must the writer preserve?

The target here is the signed support effect, obtained by subtracting two scalar outputs from the same reader. Two bodies can share a message without loss when their response rows differ only by a separate offset per command. Two supports can share a message without loss only when their response columns agree. These asymmetric requirements determine the minimum lossless packet lengths for observable identities on a complete grid.

[writer.py](writer.py) computes the exact best worst-case error for fixed packet assignments. It builds constraints on response differences between support messages for each body message and command. The largest directed cycle mean gives the smallest feasible tolerance. This is a separate graph from the training graph. A bad packet assignment is an obstruction even for an unrestricted reader. The optimum does not have to be attainable by the proposed neural opening.

[check_lp.py](check_lp.py) verifies the answer independently. For a fixed body and command, the maximum pair difference of residuals equals their range, which is twice the smallest maximum absolute residual after subtracting one free row offset. This yields a linear program directly on the original scalar table. The largest numerical discrepancy between the two methods was $1.14\times10^{-13}$ mm across the [108 mask and radius combinations](writer.json) in the reference run.

### Five-bit diagnostic

Drop one of the six sign axes independently for each role in the frozen grid described below. Keep the two masks and the grid radius in shared configuration. The maximum over all commands and signed comparisons gives the following **optimal worst-case errors** in the old network's displacement units.

| Omit on both roles | Radius 0.5 | Radius 1 | Radius 2 |
| --- | ---: | ---: | ---: |
| Axis 6, lowest variance | 0.198 | 1.040 | 1.185 |
| Axis 5, best of 36 choices on these grids | 0.100 | 0.482 | 0.759 |

For a deployable diagnostic, [selection.py](selection.py) stores five active bits per role in a padded byte. A query averages the old model over the four combinations of missing signs. It uses no hidden sign and costs four model evaluations. On complete scalar grids where every message represents two objects per role, this uniform completion rule has at most **1.5 times the optimal worst-case signed error**. The note proves the factor is sharp. The guarantee depends on the specified grouping, target and access to the shared model.

For each of nine radius and speed cells, choose which axes to omit on the four cells sharing neither its speed nor its radius. Applying the completion rule on the scored cells lowers the median maximum error from 0.715 to 0.483 model mm relative to dropping the lowest-variance axes. Seven cells improve. The two regressions are radius 0.5 at 0.60 m/s and radius 2 at 0.24 m/s. Choosing by the simple completion rule's own calibration error gives **identical choices in all nine cells**. These folds reuse an exposed network and synthetic grids. [All selections and results](selection.json) include the additional RMS selector. Mask indices start at one in the JSON.

### Can a writer adapt before knowing the partner?

The [conditional writer](adaptive/README.md) preserves the first four signs and uses them to choose the fifth transmitted bit. Two shared 16-bit tables suffice. On the same exposed model, signed RMSE against its uncompressed six-sign grid falls from 0.19611 to 0.16715 model mm relative to a global RMS rule. The body rule stays constant and the support rule adapts. [Independent fitting](adaptive/writers.py) and joint scalar optimization yield the same partitions. The [certificate](adaptive/optimality.py) proves that they minimize the squared signed calibration loss among **all** partitions into pairs on the nine folds. It makes no prediction about unseen combinations.

In a separate [follow-up](adaptive/STRESS.md), calibration excludes the scored pairs and command. With a fixed four-sign prefix for all methods, adaptive selection beats global selection on 16 of 18 cells. Gains from using embedding targets over full trajectories remain unproven. The [sensor implementation](adaptive/conditional.py) tests the packet interface only.

## How well does the opening approximate a frozen JEPA?

We queried [one archived pilot](../shared.npz) on a controlled grid of synthetic messages. Each role varies the signs of its six standardized principal coordinates at a fixed radius before applying the old codec. Six bits index 64 choices **given this grid and radius**. This says nothing about reconstructing arbitrary 32-bit packets. The grid may include histories that cannot occur physically.

Each calibration block contains 32 body codes and 32 support codes. The scored block holds out the remaining 32 of each, so neither role was used in fitting the approximation. A single pair of projections is estimated from calibration embeddings by truncated higher-order SVD across the three commands. The mixed matrices are solved by least squares. The commands themselves are known. [bind.py](bind.py) implements all three with one PyTorch opening. The calibration serves only to approximate the frozen model.

Median relative squared error of the double-centered latent table, as a percentage of the frozen interaction energy. Lower is better. The 90 cells overlap.

| Opening | Mixed coefficients per output | Parity splits · 36 cells | Random splits · 54 cells |
| --- | ---: | ---: | ---: |
| Six raw signs | 36 | 5.810% | 7.129% |
| Products projected to six shared features | 36 | **0.396%** | **1.639%** |
| Products projected using two other commands | 36 | 0.397% | 1.698% |
| All signs and products at full width | 441 | 0.373% | 1.647% |

The shared projection adds 252 parameters. It beats the raw signs in every cell. The full-width alternative wins all parity cells and 27 of 54 random cells against the shared projection. **The scalar control matters.** Selecting width-six features directly from the frozen displacement outputs at 200 ms beats the embedding-derived features on that scalar in 36 of 36 parity cells and 25 of 54 random cells. This remains a test of fidelity to a network, with no simulator truth. The [previous physical result](../inertia/README.md) on a coupled system was unfavorable to the response curve.

[checks.json](checks.json) also includes full-grid projection errors. Those coefficients use the scored table itself and give capacity diagnostics only. [transfer.json](transfer.json) is the held-code comparison. It contains every row, all three radii (0.5, 1, 2), the three speeds (0.24, 0.42, 0.60 m/s), all four parity orientations and three random partitions (seeds 0, 1, 2) with their complementary folds. The scalar and latent error denominators are separate. A zero interaction predictor scores 100%.

## Next decision

Under the [January plan](PLAN.md), a single five-bit rule reused for three commands improves signed model fidelity by 17.38% on the pilot. With separate unquantized axes, [both transfer tests](reuse/transfer.json) fail on five further fits. Do not copy the pilot rule to sensor codes. On complete pilot tables the compiled triples remove the extra approximation error for the projected quadratic response but improve fidelity to the original network by only about 0.1%.

The [test on missing pairs](partial/README.md) rejected the robust writer advantage. All six predictive embedding fits passed validation but violated the proposed bound in aggregate. The [test of teacher geometry](teacher/README.md) rules out a distinct learned metric from exact contrast preservation for the common-reference writer. The [test with repeated measurements](reliability/README.md) rejects the learned metric and the proposed learned selector. The [timing study](selection_law/README.md) identifies a benefit from the measurements and fitted reader. Stop varying the selector on this example. The [composition study](composition/README.md) solves a finite case where every deletion fails. The [next test](../../nextstep.md) asks whether changing the training target improves a common held prediction at fixed memory. The [original rank audit](reuse/design.json) lists additional calibration pairs if the starting design remains fixed. The [alternative](reuse/coverage.json) changes that design. Keep the [evidence boundary](../../AIDR/10-seal-messages-before-recombination.md) and sensor fitting hold.

## Reproduce

From the repository root with Python 3.12, NumPy 2.3.5 and PyTorch 2.8 CPU, run

```bash
cd capsule/architecture
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest -v test_architecture
python bind.py
python audit.py
python transfer.py
python writer.py
python selection.py
```

The tests reproduce all four JSON files with tolerances for linear algebra and check the batched predictor against the original independent demo. The audit imports the training parameter generator but never calls the integrator, the training runner or an evaluation draw. The four audit commands print JSON. For the independent LP check, run `python check_lp.py` with SciPy 1.17.0. The PDF sources use ReportLab 4.4 for the checked-in figures and pdfLaTeX for the note. See the [adaptive tests](adaptive/README.md#reproduce) and [conditional reader tests](reuse/README.md#reproduce) for the additional dependencies and optional checkpoint replay. The note includes [conditional reading](reuse/reader.tex), [pair selection](reuse/crossing.tex), [abstention and memory bounds](evidence/evidence.tex), [reuse across contexts](partial/partial.tex) and [teacher geometry](teacher/teacher.tex). The [timing study](selection_law/README.md#reproduce) has its own replay and standalone note. For repeated measurements and perturbation bounds, use the [reliability replay](reliability/README.md#reproduce). See the [teacher replay](teacher/README.md#reproduce) for the two finite studies. See the [new tests](partial/README.md#reproduce) for the observation design, packet reader and gradients. See the [abstention and writer tests](evidence/README.md#reproduce) for their replay instructions. See the [fixed-budget reproduction](reuse/READING.md#reproduce) for the additional tests. To regenerate all figures and the note from this directory run `python figures.py`, `(cd adaptive && python plots.py)`, `(cd reuse && python plots.py && python comparison_plot.py)`, `(cd evidence && python fig_evidence.py)`, `(cd partial && python figures_partial.py)`, `(cd teacher && python figures_teacher.py)`, `(cd reliability && python plots.py)` and `pdflatex Capsule-JEPA.tex` twice. The note includes links to primary work on JEPA, interaction modeling, Boolean Fourier analysis, multidimensional SVD and graph estimation.
