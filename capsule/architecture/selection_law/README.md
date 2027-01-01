# When does knowing what matters save a bit?

[Eight-page note](Capsule-JEPA-Timing.pdf) · [LaTeX](Capsule-JEPA-Timing.tex) · [Architecture](../README.md) · [Next decision](../../../nextstep.md) · [Reproduce](#reproduce)

A capsule must preserve how an object interacts with an unseen partner. In this example a shared measurement artifact looks just like a useful interaction. We study which properties the writer can safely omit before it sees the new partner or command.

**Decision.** Early information can reduce the exact local memory requirement by one bit in the four-property model. The trained JEPA makes the right deletion on both roles in all 24 changed panels. Linear selection makes the same choices. The prospective test for a benefit from the learned target fails. This study uses synthetic inputs and a calibrated change in measurements. No physical intervention or general learned advantage has been established.

## P0 · A memory limit and an evidence limit

[Proofs, pp. 2–3](Capsule-JEPA-Timing.pdf#page=2) · [Finite check](boundary.py) · [Results](boundary.json) · [Separate input audit](inputs.json)

Take the full product of two binary profiles. Two properties always contribute and exactly one of two further properties contributes. Products occupy separate orthogonal directions. Candidate gain is one. The table gives the smallest possible worst Euclidean interaction error over deterministic local writers, arbitrary readers, possible laws and rectangles. A rectangle measures the change in effect of swapping partners when the first object changes.

| Bits per object | Law known before storage | Law revealed at opening | Law never revealed |
| ---: | ---: | ---: | ---: |
| 2 | 1 | 1 | 1 |
| 3 | 0 | 1 | 1 |
| 4 | 0 | 0 | 0.7071 |

The general threshold with $d$ common properties and one active among $r$ candidates is $d+1$ bits for early disclosure and $d+r$ for late disclosure. When the law stays hidden, even the full profile leaves minimax error $\sqrt{1-1/r}$. The theorem concerns exact knowledge at one fixed command. The experiment below uses noisy calibration and fitted readers.

Given two observations $V_1=F+N+e_1$ and $V_c=F+cN+e_c$, bounded separately by $\|e_i\|_2\leq\epsilon$, an unchanged setting allows identical data under the two swapped laws. When $c\ne1$, the set of clean responses under an unrestricted artifact is exactly the ball around $(V_c-cV_1)/(1-c)$ of radius $\delta=(1+|c|)\epsilon/|1-c|$. This relies on a known gain and unchanged clean response.

A separate [input audit](audit_inputs.py) checks the earlier two-cut bound on six new seeds and both roles. At perturbation 0.04, it recovers both labels in 12/12 planted cases and rejects all 12 continuous controls under the assumed input model. P1 uses four directly readable channels, so this audit does not validate its sensor assumptions.

## P1 · What the neural target contributes

[Protocol](PROTOCOL.md) · [Worlds](worlds.py) · [Writer](writer.py) · [Forecast digests](forecasts.json) · [All scores](scores.json)

The two writers retain three of four noisy binary channels each. Every candidate has the same local cost. Shared storage comprises two omission indices of two bits each, eight means and 600 binary64 coefficients. The experimental packets are padded to one byte each. A joint-embedding predictor with a detached moving-average target ranks 16 mask pairs during calibration. Every method uses the same ridge reader for a given panel. At deployment the code uses local thresholding, a fixed omission and bit packing. Neither the teacher nor the partner is available to the writer.

Six paired seeds × two laws × two settings × two noise levels give 48 panels. The two unchanged laws share identical inputs for every noise level and seed. We fit five objectives on each of 36 distinct arrays. The [lock](lock.py) records all choices, packets, predictions, coefficients and calibration diagnostics by digest before [scoring](score_law.py) on new profiles and commands. The primary metric is each panel's maximum error in vector double changes, averaged over twelve panels. Values show separate / shared bodies. Lower is better.

| Setting | Noise | JEPA with constraint | Linear rule | Protect both candidates | Four bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeat | 0.02 | 1.645 / 1.645 | 0.795 / 0.795 | 1.819 / 1.818 | 1.103 / 1.103 |
| Repeat | 0.16 | 1.688 / 1.687 | 0.910 / 0.910 | 1.833 / 1.829 | 1.165 / 1.168 |
| Gain +0.5 | 0.02 | 0.110 / 0.110 | 0.110 / 0.110 | 1.463 / 1.467 | 0.123 / 0.123 |
| Gain +0.5 | 0.16 | 0.842 / 0.846 | 0.842 / 0.846 | 1.579 / 1.603 | 0.944 / 0.945 |

Under changed measurements every three-bit selector except the forced protection of both candidates produces the same choices. All four learned-target comparisons fail. At high noise the correct masks still lose more than half of 1/432 signed rare effects per layout. See the scores for all 15 selectors plus the full reader, both blocks, support RMSE, rare error, loss fraction and individual records. Each layout reuses the fitted model and the six seeds remain the independent draws.

## Distinguishing a good guess from a unique choice

[Whole-response design](COMPATIBILITY.md) · [Fresh forecast digests](fresh.json) · [Scored comparison](audit.json) · [Interaction diagnostic](INTERACTION.md) · [Integer verification](CERTIFICATES.md)

A **whole-response** writer is compatible if and only if every cell defined by two messages and a command has minimum enclosing radius at most $\delta$. The [implementation](compatibility.py) returns a choice only if exactly one candidate is compatible. Multiple choices indicate ambiguity and an empty set indicates failure of the assumptions. The pairwise shortcut agrees here but can accept an equilateral triangle that the joint test rejects.

An **interaction-only** writer can also tolerate arbitrary row and column effects. On a complete grid its clean table must take the form $T_{a(i),b(j)}+\alpha_i+\beta_j$. The [first search](interaction.py) classified 765/768 decisions under its cap and [left three open](interaction.json). A [separate arithmetic check](certificates.py) resolves all 768 using exact inequalities on the stored binary64 views and nominal decimal bounds. Of those, [101 are feasible and 667 infeasible](certificates.json). No prior decision changes. This test is retrospective and does not change the learned-target result.

| Cases, 12 per row | Noise | Gain | Unique by collision bound | Unique by interaction feasibility | Unique by whole response |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 0.02 | +0.5 | 12 | 12 | 12 |
| Initial | 0.16 | +0.5 | 1 | 1 | 12 |
| Fresh | 0.16 | +0.5 | 0 | 0 | 12 |
| Fresh | 0.16 | −0.5 | 12 | 12 | 12 |

All unique declarations are correct. Every test retains the planted writer. With fresh positive-gain observations, two or four choices of mask pair can reproduce all calibration interactions within the model. The simple linear selector nevertheless picks the planted choice every time. It can exploit the generator's product form. The feasibility test deliberately allows an unrestricted table within its stated class. Compatibility says nothing about unseen pairs without further assumptions.

With the sign change, all twelve linear selections and packets stay the same. Their mean maximum errors fall from 0.749 to 0.271 and from 0.761 to 0.271 with no lost rare contrast in either setting. The two views use the same noise draws. This change affects the calibrated reader. No new neural model is fitted. The operation has no established physical implementation.

## Reproduce

Run from this directory. The reference environment used Python 3.12.16, NumPy 2.3.5, PyTorch 2.8.0 CPU and ReportLab 4.4.10. Numerical libraries and CPU kernels can affect bitwise replay. A second complete run on the reference stack reproduced all eight JSON files byte for byte. The raw forecast arrays are kept outside the repository and regenerated locally. The scorers verify every record before opening test targets. A digest mismatch stops the comparison.

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$(mktemp -d)"
sha256sum --quiet -c SHA256SUMS
python -m unittest -q test_law
python boundary.py > "$out/boundary.json"
python audit_inputs.py > "$out/inputs.json"
python lock.py "$out/base"
cmp "$out/base/forecasts.json" forecasts.json
python score_law.py "$out/base" > "$out/scores.json"
python compatibility.py "$out/fresh"
cmp "$out/fresh/fresh.json" fresh.json
python audit_choice.py "$out/base" "$out/fresh" > "$out/audit.json"
python interaction.py "$out/base" "$out/fresh" > "$out/interaction.json"
python certificates.py "$out/base" "$out/fresh" > "$out/certificates.json"
for f in boundary inputs scores audit interaction certificates
do
    cmp "$out/$f.json" "$f.json"
done
python plots.py
sha256sum --quiet -c SHA256SUMS
```

Build the PDF from the parent architecture directory. The TeX source uses the two vector figures generated above. A rebuilt PDF can have a different timestamp.

```bash
cd ..
pdflatex -halt-on-error selection_law/Capsule-JEPA-Timing.tex
pdflatex -halt-on-error selection_law/Capsule-JEPA-Timing.tex
```
