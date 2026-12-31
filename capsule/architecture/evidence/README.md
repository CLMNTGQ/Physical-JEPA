# Can the capsule determine the direction of a change?

[Proofs and figures, pages 25–30](../Capsule-JEPA.pdf) · [LaTeX](evidence.tex) · [PyTorch openings](bounds.py) · [Independent pairings](pairing.py) · [Reproduce](#reproduce)

A support change compares two supports under one body. An interaction is the difference of that change under two bodies. A positive or negative answer requires the entire interval to clear zero by $10^{-9}$. Otherwise the opening abstains. **Coverage** is the fraction of all queries getting a strict answer. Every percentage below concerns synthetic tables or a specified predictor. Physical prediction accuracy and a JEPA-specific advantage remain open.

## What should the encoder preserve?

On a complete scalar response table, two bodies may share one message without losing the sign of any interaction exactly when their rows differ only by a command-dependent constant. The same holds for support columns. With ties and both orientations required, the smallest codes for interaction signs also recover the exact interaction values. For a single support change, the response ordering across supports suffices on the body side. See Theorem 16 and the [exhaustive checks](test_collisions.py).

For a controlled loss, [pairing.py](pairing.py) measures a body pair by the maximum change it induces in a support comparison over every command. This ignores additive main effects. The support calculation uses the transposed table. Independently match each role to minimize the largest distance within a code. Each code represents exactly two objects. The shared reader averages four completions per cell and predicts the interaction by differencing its cell outputs.

**Theorem 17.** On the same complete table, the worst absolute interaction error is at most twice the best possible error among all balanced pairings with any decoder. The constant is sharp, even with unique independent optima. The [checks](test_pairing.py) enumerate alternative encoders and compute the best unconstrained decoder by the midpoint of each query range. They include an example approaching a factor of two, an additive perturbation and a 64-to-32 code map.

```python
import numpy as np
from pairing import fit_writers, block_reader, worst_error

# Two commands, four original objects per role, two messages per role.
x = np.array([0., 0.1, 2., 2.2])
f = np.stack([np.outer(x, x), np.outer(x, x**2)])
body, support = fit_writers(f)
reader = block_reader(f, body, support)
i, j = body.write(0), support.write(2)
print(reader[:, i, j], worst_error(f, body, support))
```

Fitting needs the full table. The writers return local integer codes, with the codebook and the shared response table counted separately. The implementation uses threshold search and maximum-cardinality matching. It is an offline reference for finite objects. If a surrogate supplies the table and every interaction error is independently bounded by $\tau$, the error guarantee becomes $2R_*+3\tau$, where $R_*$ is the optimal error on the true table. The code accepts `worst_error(truth, body, support, fitted=surrogate)` for evaluation. This does not produce a prospective bound on $\tau$.

## Which signs can a known predictor guarantee?

Assume one omitted sign per object. A predictor can be evaluated at all four compatible completions of a cell. In every comparison one object must keep the same hidden sign through all of its appearances. Independent cell intervals lose this constraint. The [frozen protocol](FROZEN.md) compares both openings on the same predictor calls at 256 selected packet pairs, two normalized commands and three grid radii. These pairs omit comparisons of equal codes.

| Five previously inspected fits, seeds 1802–1806 | Support sign | Interaction sign |
| --- | ---: | ---: |
| Treat cells separately | 89.80% | 57.89% |
| Share one hidden state per object | 95.68% | 89.95% |
| Also transmit the missing sign of each body | 97.02% | 96.97% |
| Instead transmit the missing sign of each support | 98.61% | 92.95% |

[Scores by fit](frozen.json) · [Enumeration](frozen.py). The shared opening decides 181,331 of 201,600 interactions against 116,697 with separate intervals. All declared signs agree with every compatible assignment. No probability assumption is needed. Both methods use four network evaluations per cell before caching, eight per support contrast and sixteen per interaction. Sending additional signs costs one or two active bits for the support contrast and two for the interaction. The extra-bit rows average uniformly over the disclosed signs.

### Include collisions

For uniform distinct pairs, a message collision on either side prevents a strict interaction answer. With 64 objects and 32 messages per role the best possible collision ceiling is $(62/63)^2$ for the interaction. This ceiling is attained by ordered groups for a product table. It need not be attainable for a particular network.

| All inputs, body keeps sign six | Support sign | Interaction sign |
| --- | ---: | ---: |
| Support switches between signs five and six | 92.71% | 83.21% |
| Support always keeps sign five | 92.77% | 83.14% |
| Support always keeps sign six | 93.22% | 83.92% |
| Ceiling from collisions | 98.41% | 96.85% |

[Full-grid protocol](COLLISIONS.md) · [Counts](collisions.json) · [Implementation](collisions.py). The switch loses 3.15 percentage points to collisions and 13.64 to unresolved comparisons between distinct codes. A fixed rule leads. The full population differs from the two selected rectangles, even after removing collisions. Counts of 3,870,720 support changes and 121,927,680 interactions use exact multiplicities over 30 settings. They are dependent queries on the same exposed fits. This retrospective audit selects no new policy.

### Open a projected latent

[CompletionOpening](bounds.py) implements Proposition 15 for a known bilinear predictor and one fixed linear projection. The nonlinear frozen audit above uses direct enumeration. Both return the extrema over compatible inputs. For $m$ completions per object the bilinear version uses up to $m^2$ transformed differences and $2m^3$ feature dot products after expansion. Complexity is exponential in the number of hidden bits.

```python
import torch
from bounds import CompletionOpening
from model import CapsuleJEPA
from opening import write

torch.manual_seed(7)
source = CapsuleJEPA.quadratic(bits=17, rank=16).opening.double()
rule = (0, 5, 6)
reader = CompletionOpening(source, rule, rule, torch.ones(source.latent))
messages = [write(2*torch.randint(2, (3, 17))-1, rule) for _ in range(4)]
body, first, second, other = messages
q = torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.double)
print(reader(body, first, second, q))
print(reader(body, first, second, q, other))
```

Arguments denote distinct objects even if codes collide. A returned `sign` of zero denotes abstention. [Independent enumeration](verify_opening.py) with one or two switches and 16 transmitted bits matched both endpoints within $7.11\times10^{-15}$ in float64 on 512 random-weight queries. Another 256 checks concern the portable pilot. See [verified.json](verified.json). No sensor model was trained.

## When can an unknown conditional mean be certified?

[Protocol committed before scoring](https://github.com/CLMNTGQ/Physical-JEPA/commit/340ac7825461809c893821815bfc2ddd0a301b85) · [Prediction digests](https://github.com/CLMNTGQ/Physical-JEPA/commit/3b3c696b23dd3d2b0ed5b047064a735639ab540b) · [Construction](PROTOCOL.md) · [Scores](results.json)

This separate test models an unknown **mean** with nine bounded coefficients. Each of 12 draws has four laws with identical fitting tables. Theorem 14 gives the sharp interval after noiseless measurements of other pairs. Fitting uses 1,536 means, the specified extra pairs and eight disjoint validation values. Validation can veto the model but never shrinks the intervals. Scoring uses other pairs at normalized commands −0.5 and 0.5. For each of five designs, the 48 worlds yield 86,016 support and 645,120 interaction queries.

| Additional pairs | Rank | Support sign | Interaction sign | Select 99 wins / losses / abstentions on signed MSE |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 8.07% | 47.98% | 0 / 0 / 48 |
| Nine on one support | 1 | 12.02% | 49.28% | 0 / 0 / 48 |
| Three independent directions | 3 | 17.03% | 51.05% | 0 / 0 / 48 |
| Six independent directions | 6 | 39.53% | 62.13% | 8 / 4 / 36 |
| Nine independent directions | 9 | 100% | 100% | 34 / 14 / 0 |

All 240 in-family cases passed the checks. No interval missed and no certificate was wrong. Assuming the omitted sign depends only on the selector and survivor gave 10,042 incorrect support signs without abstention. Perturbing two held responses outside this family reversed a sign despite passing the checks. On the frozen predictors, all 18 unquantized and three quantized settings fail the required degree test at the original tolerance. **Withhold the mean guarantee on these networks.**

[MeanOpening](bounds.py) uses the coefficients and region from [predict.py](predict.py). It refuses a rejected calibration and accepts the same query form as above, with five-bit packets. The [API test](test_evidence.py) checks NumPy and PyTorch answers at all five budgets. Intervals for gains use one common law for all queries.

### Matched heads and additional costs

| Head | Support RMSE | Interaction RMSE | Support RMSE after nine independent pairs | Interaction RMSE after nine independent pairs |
| --- | ---: | ---: | ---: | ---: |
| Fixed 255 or quadratic 256 | 0.70231 | 1.02334 | 0.32260 | 0.46583 |
| Select 99, 255 columns | 0.62871 | 0.91556 | 0.16191 | 0.22562 |
| Frozen ReLU bank, 255 columns | 1.25839 | 1.81511 | 1.09266 | 1.56951 |
| Full 386 | 0.60858 | 0.88889 | <6e−15 | <6e−15 |

The fixed 255 drops one body-only product, which cancels from both metrics. At 255 columns each precomputed design has 512 rows, one QR factorization, three right-hand sides, and one 255-term dot product after interpolating coefficients per command. Three float64 coefficient vectors cost 6,120 bytes. Selection examines 386 terms and needs a 230-bit mask, 29 bytes if packed. The ReLU bank regenerates 2,794 weights and biases from a seed. The full calibration fit costs 9,264 bytes plus 80 to 728 bytes for a center, null basis and radius. These are numeric payload sizes. NumPy masks, PyTorch term indices, feature construction and working memory cost extra. Equal-width comparisons do not establish equal end-to-end compute. The corrected full fit wins on this construction.

## Reproduce

From the repository root with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.8 CPU, NetworkX 3.7 and ReportLab 4.4.10. Use the same linear algebra libraries for byte-level comparison. A different QR pivot or singular-vector convention can affect prediction hashes.

```bash
cd capsule/architecture/evidence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -m unittest -v test_evidence test_collisions test_pairing
out=$(mktemp -d)
python predict.py > "$out/sealed.json"
cmp sealed.json "$out/sealed.json"
python evaluate.py > "$out/results.json"
cmp results.json "$out/results.json"
python verify_opening.py > "$out/verified.json"
cmp verified.json "$out/verified.json"
python frozen.py > "$out/pilot.json"
python collisions.py > "$out/pilot-collisions.json"
python fig_evidence.py
```

The scorer checks the archived digests before requesting held means in each world. The figures use the archived results. The portable pilot is checked in. Replaying all fits requires the verified local cache from the [checkpoint preparation](../reuse/README.md#optional-replay-across-fits). Set `CACHE` to its absolute path. No new integrations or training were used in this audit.

```bash
python frozen.py --cache "$CACHE" > "$out/frozen.json"
python collisions.py --cache "$CACHE" > "$out/collisions.json"
cmp frozen.json "$out/frozen.json"
cmp collisions.json "$out/collisions.json"
```
