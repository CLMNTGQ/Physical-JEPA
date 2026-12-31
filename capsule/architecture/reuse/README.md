# What must a reader compute after conditional compression?

[Proofs and figures, pp. 12–20](../Capsule-JEPA.pdf) · [TeX](reader.tex) · [Dictionary](basis.py) · [PyTorch](opening.py) · [Original plan](../PLAN.md)

One object sends a selector $t$ and one survivor $z$. When $t=+1$ it sends $a$, otherwise it sends $b$. The other role and the future command are unknown at writing time. Even a quadratic response to the original signs may require **three-way products of transmitted signs**. This changes which operations belong in the reader.

## An example where the ranking reverses

Take four independent fair signs and $F=5(a+b)+5t(a-b)+6u(a-b)$. All three methods transmit three bits. The best prediction given $(t,u,z)$ is $10z+6tuz$.

| Three-bit message and reader | Exact mean squared error |
| --- | ---: |
| Best fixed deletion and unrestricted reader | 50 |
| Conditional deletion and best quadratic reader | 72 |
| Same message with the product $tuz$ available | **36** |

The extra product recovers information that was already present in the message. The irreducible error is 36 for this packet. [Enumerated example](capacity.json)

## Theorem 7 · Exact dimension

For $k$ disjoint switches mapping $B+k$ signs to $B$ bits, the minimum number of **nonconstant** features in one fixed dictionary with an affine readout for the conditional means of **all** degree-at-most-$p$ input polynomials is

$$
D(B,k,p)=\sum_{j=1}^p [w^j]\, (1+w)^{B-2k}(1+3w)^k.
$$

Every packet must have positive probability. Conditional on it, the omitted signs are independent. Each omitted sign has a conditional mean strictly between −1 and 1 depending only on its own selector and survivor. The packet coordinates may be correlated. Each switch contributes three independent nonconstant functions $t,z,tz$ at input degree one. Counting products across at most $p$ groups gives the dimension. Invertibly relabeling packets preserves it. A single predictor can need fewer features.

| Input signs per role | Switches | Bits sent | Features for degree two | Mixed width in the example |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 16 | 136 | 16 |
| 17 | 1 | 16 | 150 | 16 |
| 18 | 2 | 16 | 165 | 16 |

With one switch, add the 14 products $tzu_j$ involving an untouched bit $u_j$. For two roles at width 16 this costs 448 additional shared projection coefficients compared with ordinary quadratic features on the packets. No extra bits cross the interface. With two switches a fourth-order product appears.

For a bilinear interaction, compilation additionally assumes the hidden parts of the two roles are conditionally independent given both messages and the command, and each local conditional law depends only on its own packet. A nonlinear output after the interaction need not commute with averaging. Page 14 gives a counterexample to locality. Page 15 derives an exact test for whether a selector can beat the best fixed deletion on a uniform sign cube. Page 16 bounds how far a win is from a tie on a common table.

## Try the reader

Run this example from `capsule/architecture/reuse`. It uses randomly initialized weights and fair omitted signs. The command reaches the reader after both packets have been written.

```python
import torch
from opening import CompiledOpening, write
from model import CapsuleJEPA

source = CapsuleJEPA.quadratic(bits=17, rank=16).opening.double().eval()
rb, rs = (3, 10, 14), (8, 2, 15)
reader = CompiledOpening(source, rb, rs)
x, y = (torch.randint(0, 2, (4, 17)).double() * 2 - 1 for _ in range(2))
body, support = write(x, rb), write(y, rs)
assert body.shape == support.shape == (4, 2)
out = reader(body, support, torch.full((4, 1), .42, dtype=torch.double))
assert out.shape == (4, source.latent)
```

Rules are zero-based triples `(selector, kept_if_positive, kept_if_negative)`. Supply a list for multiple disjoint switches. The compiler orders selector bits first, then untouched inputs in order, then survivors, low bit first. The historical five-bit audit in [packets.py](packets.py) uses a separate byte layout with the survivor at the low bit. Use the corresponding decoder for each.

[Tests](test_opening.py) compare one compiled opening with explicit weighted enumeration. With one or two fair switches per role the largest absolute discrepancy on 256 random pairs per configuration was below $3.56\times10^{-15}$ in float64. This is a numerical identity check. Runtime and physical accuracy remain unmeasured.

## Does the writing rule transfer?

The following five-bit diagnostics approximate the signed change of support at 200 ms **as predicted by each frozen network**. They measure fidelity on synthetic codes. They do not measure physical accuracy or validate the proposed 16-bit sensor writers.

| Comparison | Fixed RMSE | Conditional RMSE | Reduction | Decision |
| --- | ---: | ---: | ---: | --- |
| [Pilot, original quantized grid](results.json) | 0.18733 | 0.15477 | 17.38% | 9/9 cells improve |
| [Five further fits, recalibrated](transfer.json) | 0.23730 | 0.22568 | 4.90% | 2/5 pass |
| [Same fits, unchanged rules](transfer.csv) | 0.37194 | 0.39416 | −5.97% | 2/5 pass |

- [Pilot protocol](PROTOCOL.md) · [Frozen messages](sealed.json) · [Margins](margins.json). Calibrate once on equal prefix parity at two radii and two commands. Reuse the same bytes across nine opposite-parity settings. The body keeps sign six. The support keeps sign five when sign one is positive and six otherwise. The four-sign rules produce the same packets. The change in support effect under body replacement improves by 11.54% in RMSE. The pilot reader averages four completions of the original network. Its single call on mean inputs is an approximation distinct from the exact bilinear compiler above.
- [Transfer protocol](TRANSFER.md) · [Verification and axes](registry.json). The comparison across fits uses separate unquantized principal coordinates. The pilot gain there is 12.76%. Both transfer tests miss the requirement of four passing fits and at least 5% pooled improvement. Axis meanings can change across fits. All fits share the same development data. Thirty controls are included. No generalization or JEPA-specific gain follows.
- [Coordinate sensitivity](axes.csv) · [Exploratory calibration](selection.json). On earlier complete-grid folds the one-sign rule improves in 43 of 225 layouts, ties in 181 and loses in one. Searching all 126 single-role partitions per side on calibration improves signed RMSE by 1.94% across six unquantized fits while worsening double-change RMSE by 1.70%. Keep the original decision.

## What limits the original reader?

On the [complete pilot tables](OPENING.md) adding the required triples closes the entire extra approximation gap for a degree-two projection. On the original network, [the same change](capacity.json) only lowers signed RMSE from 0.89140 to 0.89052 model mm. The best arbitrary packet reader reaches 0.15548. These projections use all responses and unrestricted feature coefficients. Their scores cannot be compared directly to held-pair scores.

[Decomposing the remaining squared gap](residual.json) attributes 92.47% to terms involving both roles. Products of degree at most three on each side cover 94.69% of the gap on these exposed tables. The categories overlap. This suggests comparing a restricted interaction model with a nonlinear reader on identical packets, using independent data and a fixed computation budget.

[The rank audit](design.json) shows why extra terms require a different experimental design. With equal prefix parity, 18 directions are invisible for either the quadratic or compiled dictionary. All cubics per role leave 200 directions invisible. The listed extra pairs are sufficient in the noiseless full-cube design per command and radius. No additional response was queried for the design. Remove calibration pairs from future scores and compare readers on the same remaining pairs. Recheck conditioning on actual codes before fitting.

**[Follow-up at fixed observation count](READING.md).** Changing the choice of pairs after freezing the packets restores full rank for the compiled dictionary without extra pairs. Selecting which products to read helps at comparable storage on the full parity split. Four other designs reverse the result. Pages 21–24 derive the stability test and an exact sensitivity formula.

## Reproduce

Tested with Python 3.12, NumPy 2.3.5, PyTorch 2.8 CPU, SciPy 1.17.0 and ReportLab 4.4.10. From the repository root, the following commands use the checked-in pilot without integrating trajectories or training a model.

```bash
cd capsule/architecture/reuse
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_opening test_reuse
out=$(mktemp -d)
python packets.py > "$out/sealed.json"
cmp sealed.json "$out/sealed.json"
python evaluate_reuse.py > "$out/results.json"
python margins.py > "$out/margins.json"
python axes.py > "$out/axes.csv"
python capacity.py > "$out/capacity.json"
python residual.py > "$out/residual.json"
python design.py > "$out/design.json"
python plots.py
```

The evaluation reads the archived seal. Figures read the archived numerical results. BLAS versions and pivot tie breaking can affect last digits and the chosen equivalent rank-completing pairs.

### Optional replay across fits

Only the [portable pilot](../../shared.npz) is included. Full replication needs all 36 local checkpoints listed in the [inventory](../checkpoints.csv). The [historical learner](../../../mode_test/learner.py) takes an output directory and one seed per run, 1801 through 1806. Rebuilding missing weights is a separate training job. The audit used existing checkpoints and verified their digests before recovering the original training arrays once with seed 271801. All 21 exported pilot arrays matched exactly. No evaluation trajectories were generated and no weights were updated in the audit.

From the same directory, with `CHECKPOINTS` pointing to the verified files and `out` set as above, run the following separately. The first command integrates the original training split. Reuse the resulting cache for all subsequent scoring.

```bash
python prepare.py "$CHECKPOINTS" "$out/cache"
cmp registry.json "$out/cache/registry.json"
python crossfit.py "$out/cache" "$out"
python select_axes.py "$out/cache" > "$out/selection.json"
```

[All per-cell errors](transfer.csv) · [Pooled decisions](transfer.json) · [Model histories and limits](../../../research/JOURNAL.md)
