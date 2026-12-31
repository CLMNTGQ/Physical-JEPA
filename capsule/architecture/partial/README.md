# Can one capsule serve more than one context?

[Architecture note, pp. 31–38](../Capsule-JEPA.pdf) · [Proofs](partial.tex) · [Packet reader and loss](latent.py) · [Two-context reader](contexts.py) · [Replay](#reproduce)

A body and a support each send a message before they know their partner, command or downstream question. The shared reader predicts one future vector. A change of support may produce a different effect under a different body. We measure the error of this **interaction** by the Euclidean norm of the four-cell difference of vector errors. This equals the largest absolute error of a unit linear readout chosen afterwards. A common shift of all rows or columns cancels. We also check the signed support effect, which can retain those shifts.

The most useful finding is a distinction between recovering a missing interaction, storing it and learning to keep it. A reader dedicated to one deployment block can give a misleading impression of how few bits are needed. All physical claims remain open.

## What does the same message have to serve?

In this [retrospective capacity calculation](contexts.json), there are two possible deployment blocks, each with four bodies and four supports. Their object sets are disjoint. Both blocks share the same commands and the reader sees only the two packets and command. Each writer can tell its own group from its signs. The prediction is queried wholly inside one block. There are no comparisons between blocks.

| Reader | Body + support bits | Shared vectors | Worst interaction error |
| --- | --- | --- | --- |
| Dedicated to the missing block T | 2 + 2 | 48 | Below $10^{-13}$ on T, as high as 0.607 on S |
| Common to S and T | 2 + 2 | 48 | Exact optimum averages 0.27638 across 24 tables |
| Local group bit on either side | 3 + 2 or 2 + 3 | 96 | Below $10^{-13}$ in both blocks in all 24 cases |

**Theorem 22.** Each domain requires four distinguishable messages per side for small error. With four messages the same labels must then be reused. A pair of permutations determines where the two tables disagree under identical packets. Half the largest disagreement in double changes is necessary by the triangle inequality and attained by the pointwise midpoint. Minimize over all 576 alignments. Every within-domain collision costs at least 0.978 across these tables and all the optima are below 0.304, so relaxing injectivity cannot improve the answer. The proof covers other alphabet sizes by extending the error on a partially shared submatrix. The [tests](test_contexts.py) include incomplete overlaps, arbitrary additive offsets, nontrivial permutations and intermediate commands.

This is a storage result under explicit access assumptions. S includes ten calibration entries. T stays out of the fit. Both tables are recovered from those same 42 fitting pairs by construction. The comparison includes all three command knots and thus all intermediate commands by convexity. It changes the task and reader from the sealed tests below. It cannot establish transfer accuracy. The smaller messages save active bits only. The fifth bit doubles the size of this table reader. An explicit block label would supply the missing information for free if allowed.

## Two studies with predictions fixed before scoring

### 1. Can uncertainty improve the writer?

[Protocol](PROTOCOL.md) · [Prediction digests](sealed.json) · [Scores](results.json) · [Geometry](geometry.py) · [Exact writer search](writers.py)

Eight objects per role have three input signs each. Each writer maps eight inputs to four pairs, using two output bits. Calibration observes 24 raw pairs at three command knots, with eight other pairs at two commands reserved for a veto. Score both remaining four-by-four rectangles at two new commands. Per world this gives 144 double changes and 96 support changes. They share objects. The 24 constructed worlds have four-dimensional targets from two specified cubic families. The 19 exposed predictors form a separate diagnostic.

Theorem 18 gives the **exact worst error over all compatible tables** for a fixed predicted vector under the declared cubic bound. A better upper bound did not give a better empirical forecast. The robust joint search reduced the mean full-grid bound from 3.840 to 3.637 against calibration-selected deletion. The primary metric averages the largest held error within each world.

| Writer | Mean maximum | Support RMSE | Interaction RMSE |
| --- | ---: | ---: | ---: |
| Fixed deletion selected from nine | 1.055 | 0.498 | 0.625 |
| Independent worst distances | 1.032 | 0.494 | 0.609 |
| Independent squared errors | **1.029** | **0.488** | **0.601** |
| Joint center fit | 1.114 | 0.507 | 0.649 |
| Joint robust fit | 1.097 | 0.513 | 0.628 |
| All three signs, fitted center | 0.371 | 0.132 | 0.175 |

The robust writer failed both primary and support criteria. Only 4 of 3,456 first-coordinate interaction signs were certified. All four were right. The independent worst-distance rule passes the fixed comparison but ties fixed selection on the entire scaled family. Retain the squared-error control. All six frozen predictive embedding fits pass validation yet 14 of 864 held interaction vectors lie outside their predicted regions. **Withhold the model-based guarantees on networks.** The full-table oracle and the first-coordinate specialist have extra information.

### 2. Which pairs should we observe?

[Follow-up protocol](CROSSING.md) · [Prediction digests](crossing_seal.json) · [Scores](crossing_results.json) · [Geometry audit](design.json) · [Sensitivity analysis](stress.json)

Split each role into two aligned groups of size $n$. Observe two complete diagonal blocks E and G plus some cells in S. T is entirely held out. Assume shared additive effects and a zero sum of the four aligned, double-centered blocks. This includes the stated cubic sign model under antipodal alignment. The arrangement must be fixed before observing the responses.

- **Theorem 19** identifies which masks determine every interaction. The missing cells of S must form a bipartite forest with some component having unequal numbers of row and column vertices. Isolated vertices count.
- **Theorem 20** shows that for $n\ge4$ the best minimal design is an $(n-1)\times(n-1)$ square and the opposite corner, up to permutations. The sharp worst amplification from a unit Frobenius observation error to a single interaction is $\sqrt{12+4n}$. The [enumeration](bridge.py) and numerical rank agree on all 8,008 ten-cell masks for $n=4$. Of 4,048 identifying masks only 16 attain the minimum. The [operator check](stability.json) covers sizes 4 through 10.

On 24 new tables, the uncompressed mean maximum falls from 0.10846 to below $10^{-13}$ against a deficient 42-pair design at the same label budget. Simple two-bit grouping on the full fitted table gives 0.97969. Page 37 explains why this last value depends on the specified reader. Each arm scores 72 interactions and 48 support changes per world at the intermediate commands, plus 108 and 72 at the knots. The 48-pair reference buys six more labels per knot and has no independent validation cells left. Checks never update a fit.

On six unquantized frozen JEPA fits the uncompressed mean maximum falls from 0.95544 to 0.71189 in normalized model units. Direct prediction and fixed teachers also improve against the designated deficient pattern. The [post hoc sweep](stress.py) shows that only 12 of 16 equally stable patterns beat that control on average. Performance ranges from 0.615 to 1.318. The chosen design ranks second. Each family has its own normalization and model output. Compare designs within each row only.

**Correction after scoring.** A shorter matrix product in the portable pilot moved a near-zero coordinate across a quantization boundary on one calibration row. We froze the eight original input codewords for each side before making pairs. [The historical replay](pilot_replay.py) checks the original prediction digest and [both scores](correction.json). The chosen pilot error changed from 1.223 to 1.259, above the 0.695 control in both cases. This corrected pilot is retrospective. The other 42 follow-up records and the entire first study replay unchanged. The original prediction files stay intact.

## How this changes the JEPA

In the bilinear predictor, a collision of two body packets makes the interaction vanish and removes the gradient of that interaction with respect to the support features. If both pairs collide, the two feature gradients vanish. Other losses can still provide signal.

[Proposition 21](partial.tex) identifies an interaction whose target norm, less a justified error bound, exceeds the desired tolerance. Its two pairs must be distinguishable. Use one minimizing bit and orientation of the squared hinge to give the corresponding pre-threshold logits a gradient, even at a tie. A teacher with identity covariance can still be purely additive and supply no interaction. Separation is necessary and can be insufficient.

In a [gradient diagnostic](gradients.json) with independent synthetic inputs, we checked the same largest teacher interaction in 64 paired initializations. At five bits the number with a head weight gradient norm at most $10^{-10}$ on either side fell from 21 to zero after adding the term. At 16 bits there were zero cases in either arm. No optimizer step, sensor fitting, physical simulation or accuracy gain follows from this diagnostic.

### Use the modules

- `PacketOpening(center, policy)` in [latent.py](latent.py) takes a three-knot $8\times8$ vector table and two pairing indices. `ContextOpening(fitted, mode)` in [contexts.py](contexts.py) provides the four finite reader modes above. Both accept `seal(role, signs)` for each role separately. Their forward pass takes only paired uint8 packets and a normalized command in $[-1,1]$.
- `transfer(e, g, square, corner)` is the general differentiable reconstruction for aligned $n\ge4$ blocks. `MissingBlock()` implements the 42-to-16 map in [the specified order](bridge.py). Its `terms` method separates the raw prediction loss from the margin term on detached EMA targets. An error radius must include structural mismatch as well as amplified measurement error. Infinity disables the margin. Omit the raw transferred loss too if the block assumption lacks justification.
- `observed_separation` uses 16 observed training futures in row-major order at one command. It needs no transfer assumption. Radius zero refers to the current teacher only. No target-block futures may enter training. These routines are optional and have no effect on existing checkpoints.

```python
import torch
from contexts import ContextOpening
from cross_seal import forecast, fresh

panel = forecast(fresh(13001), "chosen")
reader = ContextOpening(panel.fitted, "body")
body = reader.seal("body", torch.tensor([[1, 1, 1]]))
support = reader.seal("support", torch.tensor([[-1, 1, 1]]))
future = reader(body, support, torch.tensor([[0.5]]))
assert future.shape == (1, 4)
```

### Resource accounting

The finite two-bit code uses one byte per role with zero high bits, four packets for a double change. With the common enumeration, a balanced assignment needs a seven-bit index per role. The executable stores 16 byte entries across the two codebooks. For dimension $D$ a three-knot, four-by-four float64 table needs $384D$ bytes, against $1536D$ for an eight-by-eight table. A two-context reader with the extra bit uses $768D$ bytes. Normalization, physical heads and the source predictor are additional shared costs. Certification also uses the raw center, three radii and a public $64\times20$ loading matrix.

Each joint search covers 11,025 candidates and 2,352 possible contrast constraints. It maintains a lower bound per candidate and checks the full objective at the current minimizer. The robust and center-only searches use 7.21 and 9.42 new constraints on average in the first 24 worlds. This finite optimum has no scalability claim at 16 bits.

### What is close in the literature?

[C-JEPA](https://proceedings.mlr.press/v306/nam26c.html) studies object-level masking. [PhyLatent](https://arxiv.org/abs/2608.05720) addresses failures of dynamics-relevant separation. [Kaszyński](https://arxiv.org/abs/2604.03266) studies discrete communication of physical properties. [Functional coding](https://arxiv.org/abs/2204.02586) and [co-optimal transport](https://proceedings.neurips.cc/paper/2020/file/cc384c68ad503482fb24e6d1e3b512ae-Paper.pdf) provide precedents for worst-case function recovery and joint row and column matching. Our narrower question is the price of reusing independently written messages for multiple possible interactions, when the readout is selected later. Priority and any advantage from a learned teacher remain open.

## Reproduce

From the repository root. The audit used Python 3.12, NumPy 2.3.5, SciPy 1.17, PyTorch 2.8 CPU, NetworkX 3.7 and ReportLab 4.4.10. Exact digests can depend on the numerical libraries and CPU. Investigate any discrepancy before interpreting scores. Do not refresh the original seals.

```bash
set -eu
cd capsule/architecture/partial
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
sha256sum --quiet -c SHA256SUMS
python -m unittest -q test_partial test_transfer test_contexts
python score.py > "$out/portable.json"
python cross_score.py > "$out/portable_crossing.json"
for pair in "bridge design" "pilot_replay correction" "stability stability" \
            "gradients gradients" "contexts contexts"
do
    set -- $pair
    python "$1.py" > "$out/$2.json"
    cmp "$out/$2.json" "$2.json"
done
```

The two portable runs check 24 constructed records each and the included pilot. For the other 18 network records, set `CACHE` to the verified cache described in [optional replay across fits](../reuse/README.md#optional-replay-across-fits). These weights are external to the repository. The following commands continue in the same shell.

```bash
python seal.py --cache "$CACHE" > "$out/sealed.json"
python score.py --cache "$CACHE" > "$out/results.json"
python cross_seal.py --cache "$CACHE" > "$out/current.json"
python cross_score.py --cache "$CACHE" > "$out/crossing_results.json"
python stress.py --cache "$CACHE" > "$out/stress.json"
for file in sealed results crossing_results stress
do
    cmp "$out/$file.json" "$file.json"
done
python - "$out/current.json" <<'PY'
import json, sys
original = json.load(open("crossing_seal.json"))
original["records"][24] = json.load(open("correction.json"))["corrected"]
assert original == json.load(open(sys.argv[1]))
PY
```

Regenerate the vector figures with `python figures_partial.py`. See the [complete note build](../README.md#reproduce). The chronological record contains the [primary protocol](https://github.com/CLMNTGQ/Physical-JEPA/commit/f7d501edcf06019b839d266039c7f1bb3e3c380c), [first forecasts](https://github.com/CLMNTGQ/Physical-JEPA/commit/bf5164cc75b19d0f6b92144d7be4d9285dbce4d9), [first results and follow-up protocol](https://github.com/CLMNTGQ/Physical-JEPA/commit/0cc524807fe3e1910a5efa9bdf54e216d3a2bd89) and [follow-up forecasts](https://github.com/CLMNTGQ/Physical-JEPA/commit/d9718c235e0aab34fc46bfe66bd0b4511a09bb2c).
