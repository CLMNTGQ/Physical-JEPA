# Can we recover more from the same five bits?

[Proofs, pp. 21–24](../Capsule-JEPA.pdf) · [TeX](crossing.tex) · [Coverage test](crossing.py) · [PyTorch reader](budget.py) · [All scores](budget.csv) · [Reversals](robustness.json)

Two objects send five active bits each. One support sign can change meaning with its selector. The messages remain identical in every comparison below. **The products chosen at reading time matter.** On five additional frozen fits the shared selection reduces signed error by 20.39% on one design, while four alternative splits reverse the gain. This is a result about approximating networks on synthetic grids. No sensor writer or physical predictor was trained.

## 1 · What do the observed pairs determine?

For a frozen bilinear reader, let $U,V$ be orthonormal bases for the role feature spaces. Label bodies and supports by signs $b,s$. Observe the two rectangles with equal labels. If $\mu_i,\nu_j$ are the eigenvalues of $U^\top\mathrm{diag}(b)U$ and $V^\top\mathrm{diag}(s)V$, the fractions of each mode's squared energy on the observed half are

$$
f_{ij}=\frac{1+\mu_i\nu_j}{2}.
$$

Zero means a hidden direction. Otherwise the worst amplification of observed error to missing pairs in Frobenius norm is $\sqrt{(1-\min f)/\min f}$. This follows by diagonalizing the two restricted Gram operators together. [Theorem 11](crossing.tex) also covers double changes within the rectangles by centering the roles within groups. For arbitrary feature matrices, use `crossing(X, Y, b, s).audit()`. The object also returns a worst direction with `witness()` and solves least squares from the observed entries with `complete(values)`. The numerical tolerance defaults to $10^{-10}$. Review the smallest fraction alongside the numerical rank.

[Design](COVERAGE.md) · [Rank and fidelity](coverage.json). For the pilot body, the five transmitted signs are ordinary features. Matching parity on all five makes every pair of degree-two body features orthogonal under the signed split. This suffices even for an arbitrary support space. At 512 observed pairs per setting the compiled dictionary moves from rank 286/304 on prefix parity to 304/304 on full parity. The 18 missing directions in the [original calculation](design.json) still require extra observations if those exact pairs remain fixed. The new design replaces some pairs. Its dependence on the survivor rules out using it to select the writer retrospectively.

**Full rank alone cannot choose the model.** Two different 512-parameter openings interpolate all observations perfectly. The products $x_1x_2x_3 y_4y_5$ and $x_4x_5 y_1y_2y_3$ agree everywhere observed and disagree everywhere held. Averaging the unrestricted-side predictions on the held half exactly recovers the ordinary quadratic fit. Page 22 proves this identity and separates the reader error from the irreducible packet error.

## 2 · Which products should fit in the budget?

[Protocol](BUDGET.md) · [Per-fit scores, masks and digests](budget.json). Take the products of both packets through total degree four. Keep a common core of 156 and compute the 230 optional product coefficients on calibration. Retain the 99 highest sums of squared coefficients across the nine settings, ignoring body-only effects in the ranking. The selection minimizes signed calibration MSE for this core and budget before rounding because the columns are orthogonal. It does not guarantee optimal prediction on unseen pairs.

| Reader | Serialized bytes | Signed RMSE | Double-change RMSE | Signed reduction |
| --- | ---: | ---: | ---: | ---: |
| Quadratic per role | 9,216 | 0.72033 | 0.95342 | — |
| Fixed exchange of 100 mixed terms | 9,216 | 0.85495 | 1.15460 | −18.69% |
| All 386 products | 13,896 | 0.57385 | 0.76883 | 20.34% |
| Select 100 | 9,245 | 0.57351 | 0.76831 | 20.38% |
| **Select 99** | **9,209** | **0.57349** | **0.76829** | **20.39%** |
| Copy 99 from unquantized pilot | 9,209 | 0.57646 | 0.77272 | 19.97% |

All rows are pooled over the same five further difference-loss fits, seeds 1802–1806. Signed RMSE measures errors in each network's predicted effect of changing support at 200 ms, in model mm. Double changes also replace the body. The two axes of a rectangle are sampled independently with replacement. Average squared errors across both held rectangles, settings and fits before taking roots. Each fit shares its development data with the others. Every calibration pair uses four completions, 2,048 network responses per setting. The other 512 packet pairs are excluded from the reader fit. Earlier experiments already exposed these networks and grids.

The 20.39% reduction clears the proposed test on 5/5 fits. The double-change reduction is 19.42%. The same method reduces error by 5.84% and 8.52% on two direct trajectory controls. This does not isolate a contribution from JEPA training. Copying a reader mask with refitted coefficients is separate from the [failed writer transfer](transfer.json). Each model has its own axes and targets.

### Run the calibrated reader

From `capsule/architecture/reuse` with the [standard dependencies](README.md#reproduce), the first stage builds the reader from the repository pilot. The query consumes only packets and setting indices. For the paired example, index 1 specifies radius 1 and speed 0.42 m/s.

```python
import torch
from budget import ProductReader, build, pack_tables
from capacity import B, S, SIGNS, grid, load
from opening import write

# Calibration on the archived predictor
payload = build(pack_tables(grid(load())[0]))["select_99"]
assert len(payload) == 9209
reader = ProductReader(payload)

# Independent writing, followed by one query per pair
signs = torch.tensor(SIGNS)
left, right = write(signs, B), write(signs, S)
index = torch.ones(len(signs), dtype=torch.long)
result = reader(left, right, index, index)
assert result.shape == (64,)
```

Packets use [the compiler layout](opening.py). Both have one padded byte. Known radii are 0.5, 1, 2. Known speeds are 0.24, 0.42, 0.60 m/s. These are lookup indices. Intermediate or unseen commands have no fitted coefficients. In the payload the selection mask occupies 29 bytes in little-endian bit order. Next come nine rows of 255 little-endian float32 coefficients. Order is radius, speed, then the selected products in body-major order, by degree and lexicographic order within each role. The code derives its index tensor and expands weights to float64 at load time. The serialized comparison excludes runtime memory and executable code. Calibration examines 386 products, against 256 for the control. No speedup is claimed.

## 3 · Why does an identifiable reader sometimes lose?

[Stress protocol](ROBUSTNESS.md) · [All alternative splits](robustness.json). Write $G_+$ for the observed signed MSE advantage of selection over the quadratic rule, $G_-$ for the advantage on held pairs, $\Delta$ for the coefficient change and $d$ for the higher-order coefficients paired by the split parity. After removing support-group constants and averaging over settings, Proposition 13 gives

$$
G_-=G_+-8\langle \Delta,d\rangle.
$$

The minimum complementary norm that can remove a win is $G_+/(8\|\Delta\|)$. This norm is unobservable from calibration alone. The code checks the correction after scoring and the tests construct an exact tie and reversal while preserving every observed value.

Of 21 alternative designs, 15 pass, two improve by less than 5% and four regress. The range is −7.80% to +20.37% with median +15.16%. Omitting body bit four or five from the split causes all four reversals. The bits remain in the packet. All designs have orthogonal candidate products and all reuse the same tables. These are sensitivity checks, with no independent replication.

## Reproduce

From this directory, the following commands use the checked-in pilot and archived results.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest -v test_crossing
out=$(mktemp -d)
python coverage_audit.py > "$out/coverage.json"
python budget.py --out "$out"
python comparison_plot.py
```

Full cross-fit replay needs the [verified cache](README.md#optional-replay-across-fits). Set `CACHE` to its path. The stress script checks the primary scores against the committed budget results.

```bash
python budget.py --cache "$CACHE" --out "$out"
python parity_stress.py "$CACHE" > "$out/robustness.json"
```

Exact hashes assume the original numerical environment. Compare floating scores with tolerance on other platforms. Rebuild the [architecture note](../README.md#reproduce) from its parent directory.
