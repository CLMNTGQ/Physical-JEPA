# What should a three-bit capsule compute?

2 January 2027 · [Illustrated note and proofs](Capsule-JEPA-Composition.pdf) · [LaTeX](Capsule-JEPA-Composition.tex) · [PyTorch](capsule.py) · [Architecture](../README.md)

**Write three bits per object. Expand them only when the partner and command arrive.** Suppose four binary readings describe a body. The important properties are the first two readings and whether the last two disagree. A capsule can store $(A,B,C\oplus D)$. Every deletion of one raw reading loses an interaction. The eight distinct interaction profiles prove three bits are necessary and sufficient on this product.

## Can we identify the writer from past interactions?

In the [finite family](PROTOCOL.md), 420 triples of subset parities give eight messages each. They induce only 15 ways to group objects. A grouping can retain all information and still use coordinates that a bilinear reader cannot use directly.

Under the rank and offset assumptions on page 3, six profiles per role reveal the grouping. Two more chosen from the evidence identify the coordinates. A universal design fixed in advance needs ten per role. This gives 64 versus 100 calibration pairs per command on complete products. The eight-profile adaptive design is sufficient. Its minimality is open. [Integer checks and counterexample](capacity.json)

We [sealed forecasts](forecasts.json) before scoring eight unseen profiles per role at two held commands. Entries are means of the largest Euclidean double-change error on each complete held product across seven constructed laws. The noise radius bounds each calibration error.

| Local encoding and reader | Clean | Radius 0.01 | Radius 0.10 |
| --- | ---: | ---: | ---: |
| Best calibration fit after dropping one reading | 4.097 | 4.095 | 4.090 |
| First basis for the recovered grouping | 1.602 | 1.604 | 1.631 |
| Table on groups, zero for missing entries | 2.070 | 2.076 | 2.139 |
| Two-stage selection | < 1e-12 | 0.018 | 0.182 |
| Search all triples | < 1e-12 | 0.018 | 0.182 |
| Known features, fitted reader | < 1e-12 | 0.018 | 0.182 |

Both roles were identified and certified on all 21 panels. The explicit dictionary solved the clean problem, triggering the planned stop on neural comparisons. [Results with block scores, signed effects and weak directions](scores.json)

## What does the JEPA target cost?

A nonlinear teacher can turn independent additive offsets into apparent interactions. For a quadratic scalar example on page 5 we derive the exact worst-case error forced by dropping the nuisance bit. Removing additive effects before embedding changes the target. It can recover the intended invariance when the offsets carry no relevant interaction.

The [separate audit](TARGET.md) used synthetic perturbations around 32 archived reference histories with five frozen teachers. In all 160 cases, embedding before removing offsets required 16 distinct messages per role. Removing offsets first required eight. The tangent at the reference also used eight, but changed the nonlinear target again. [All counts and numerical ranks](targets.json)

**Same nonlinear target, different opening width.** On the complete uniform sign product, three bits generate three signs, three pair products and one triple product. With known product directions, `ProductOpening.compile` uses eight teacher evaluations per reference and command. The reader keeps the largest coefficient vectors. Page 6 proves optimality among bilinear readers of the same width for this product. [Lower bounds](cost.json) · [Compiled readings](expansion.json)

| Features per object at opening | Bits stored per object | Median relative error |
| ---: | ---: | ---: |
| 3 | 3 | 4.89% |
| 6 | 3 | 0.18% |
| 7 | 3 | < 1e-12 |

Each packet occupies one padded byte. At width seven the 32-output compiled reader stores 1,792 bytes of coefficients plus seven mode indices per reference and command. These are shared costs. The test measures fidelity on a complete synthetic grid. It cannot establish physical reachability, held prediction gains or an advantage from learning a target.

## Reproduce

From `capsule/architecture/composition` in the repository, use Python 3.12.16, NumPy 2.3.5, PyTorch 2.8.0 CPU and ReportLab 4.4.10. The [manifest](SHA256SUMS) includes the archived inputs and weights used by the audit. Temporary prediction arrays are regenerated locally. The forecast check compares exact bytes and can reject a different numerical stack. Keep the original digests intact.

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -m unittest -q test_composition
(cd .. && python -m unittest -q test_architecture)
python capacity.py | cmp capacity.json -
out="$(mktemp -d)"
python lock.py "$out/base"
cmp forecasts.json "$out/base/forecasts.json"
python score.py "$out/base" | cmp scores.json -
python target_audit.py | cmp targets.json -
python cost.py | cmp cost.json -
python expansion.py | cmp expansion.json -
python plots.py
sha256sum --quiet -c SHA256SUMS
```

For the PDF, run `pdflatex composition/Capsule-JEPA-Composition.tex` twice from the parent architecture directory. The new output appears there. The checksum covers the published copy in this directory.

[Next test on a common held prediction](../../../nextstep.md) · [Evidence boundary](../../../AIDR/10-seal-messages-before-recombination.md)
