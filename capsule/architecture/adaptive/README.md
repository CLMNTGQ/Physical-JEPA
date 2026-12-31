# Can an object choose which bit to keep?

[Architecture note, pp. 8–11](../Capsule-JEPA.pdf) · [Initial design](DESIGN.md) · [Results](results.json) · [Certificate](certificate.json) · [Exploratory design](STRESS.md) · [Follow-up results](stress.json)

**Keep independent adaptive selection for the next comparison.** On the synthetic alphabet of one [frozen JEPA](../../shared.npz), the first four signs of a support tell the writer which of two remaining signs to keep. The body always keeps sign six in the primary scalar fits. The rule reduces error relative to a single choice per role. We have no evidence here of a gain specific to the JEPA objective, or of better forecasts of physical outcomes.

## Write once, query later

Take the signs of six standardized principal coordinates of one role. The four leading signs index a 16-entry table. Each entry selects sign five or six. Send the four leading signs and the selected sign. The reader can recover the choice from the prefix. The writer never receives its partner, the later speed or the radius.

```python
from writers import write, completions

# The same last two signs lead to different decisions for these prefixes.
mask = 255
a = write([-1, -1, 1, -1, -1, 1], mask)
b = write([ 1, -1, 1, -1, -1, 1], mask)
assert (a[0], b[0]) == (5, 20)
assert completions(a, mask) == (9, 11)
```

| Resource | Accounting |
| --- | --- |
| Per object | Five active bits, stored in a zero-padded byte. Two compatible inputs per code in the balanced design. |
| Shared selection | Two 16-bit tables, four bytes total. The one-sign alternative needs four bits per role for ten possible rules. A general partition stored as 64 five-bit class IDs per role would take 80 bytes total. These are separate from the model weights. |
| Reader | The old codec and frozen network, the common grid radius and the requested speed. Average the output of four compatible pairs. The single-call control instead averages compatible inputs separately before the nonlinear predictor. |
| Sensor prototype | [conditional.py](conditional.py) adds fixed selectors to the [PyTorch model](../model.py). At 16 bits, 17 logits produce two bytes per role. The wiring and gradient path are tested. The sensor writers are untrained and the pilot masks have no demonstrated meaning on learned sensor axes. |

## Primary comparison

For each of three radii and three speeds, select rules on the four cells sharing neither its speed nor its radius. All 64 signs per role recur, but the original 32-bit packets are disjoint across radii. Compare the signed difference between two independently drawn supports under the same body at 200 ms. Each cell has equal weight. All errors are pooled RMSE in **model mm** against the frozen network. Its own physical errors are inherited. Cells overlap.

| Selection criterion | Signed effect | Double change | Full signed trajectory |
| --- | ---: | ---: | ---: |
| Drop lowest variance | 0.21613 | 0.25865 | 0.28689 |
| Global signed RMS, 36 choices | 0.19611 | 0.23107 | 0.24259 |
| Global worst signed error, 36 choices | 0.18907 | 0.23256 | 0.23877 |
| Independent scalar switches | **0.16715** | 0.20642 | 0.22535 |
| Joint scalar switches | 0.16715 | 0.20642 | 0.22535 |
| Independent profile matching | 0.16715 | 0.20642 | 0.22535 |
| Joint trajectory switches | 0.15748 | 0.19007 | 0.21899 |
| Joint embedding switches | 0.15636 | 0.18799 | 0.21811 |

The scalar rule clears the planned 5% and seven-win threshold against global RMS with **14.77% lower RMSE and seven wins**. It loses at radius 0.5 and speeds 0.24 and 0.42 m/s. The single-call control gives the same decision. Joint scalar optimization and unrestricted independent pair matching recover the same partitions in every fold. The learned embedding criterion reduces pooled error by 6.45% against scalar selection but has only three wins, three ties and three losses. Trajectory selection comes within 1% of its pooled score. No learned-target advantage passes the rule.

## Why independent fitting can suffice

Center the calibration outputs across supports for each body and each output channel to obtain $T$. Let $P,Q$ average within body and support codes. On complete uniform grids the mean-square signed loss is proportional to $\lVert T-PTQ\rVert_F^2$. No body centering is needed to remove a constant within each response row. The [switch solver](writers.py) enumerates 65,536 body policies and chooses each support switch independently for each such policy. This covers all $2^{32}$ policy pairs.

The [certificate checker](optimality.py) goes further. Allow any pairing of 64 objects into 32 codes on each side. Bound the loss of each candidate edge, then bound how much a change of support pairing could compensate a different body pairing. With the body pairing fixed, vertex potentials prove strict optimality of the support pairing. A linear program proposes potentials. The checker verifies the inequalities with integers representing the exact binary outputs of the run. All nine scalar calibration folds pass, proving uniqueness of the partitions up to code names. The proof covers uniform complete calibration tables, balanced pairs and an unrestricted block reader. It gives no guarantee on new cells, worst-case error or unbalanced codes.

Independent grouping and task-dependent quantization have precedents in [co-clustering](https://theoryofcomputing.org/articles/v008a026/) and [distributed functional quantization](https://arxiv.org/abs/0811.3617). The contribution under investigation is the combination of a sealed conditional bit and a checkable condition for when fitting the two writers separately suffices. Priority remains open.

## What breaks or survives?

- **Unseen pair and speed during selection.** At fixed radius split each role by parity of the first four signs. Fit using pairs of equal parity at two other commands. Score opposite parity at the third command, then reverse the split. Every object is familiar. Neither a scored pair nor any of its four completions occurs in calibration. The global control also keeps the four leading signs, leaving four choices. Signed error falls from 0.16681 to **0.15346** in aggregate, with 16 wins in 18 cells. Both losses occur at radius 1 and 0.60 m/s. The single-call score is 0.15347. Trajectory and embedding selection score 0.15494 and 0.15496. The shared network still supplies both the target and the reading operation.
- **Simpler decisions.** Using only one prefix sign or a constant gives 0.17288 on the primary grid and 0.15633 with hidden pairs. These are exploratory controls.
- **Unequal groups.** Moving individual supports lowers calibration loss on every fold. Up to three supports now share a code. Pooled primary error reaches 0.16702, a gain below 0.1%, while full signed trajectory error rises from 0.22535 to 0.23071 and worsens in every cell.
- **Missing information.** [rig.py](rig.py) checks whether unknown recording gains can make two histories coincide under bounded noise. In the worked example a shared reference reading separates the histories for noise below one third. This is a mathematical example. Matched rig observations and a justified noise model are still needed.

## Reproduce

From the repository root with Python 3.12, NumPy 2.3.5, PyTorch 2.8 CPU, NetworkX 3.7 and SciPy 1.17.0, run the following. The test suite checks the archived results and all nine certificates. The scripts print JSON to standard output. The certificate and follow-up scripts read the checked-in `results.json`.

```bash
cd capsule/architecture/adaptive
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_adaptive
python evaluate.py
python optimality.py
python stress.py
python rig.py
```

To regenerate the two new figures with ReportLab 4.4.10, run `python plots.py` here. Then run `pdflatex Capsule-JEPA.tex` in the parent directory. No simulator, neural training or external data download is used.
