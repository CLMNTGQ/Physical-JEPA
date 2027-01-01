# Can a capsule protect an interaction before it knows the partner?

[Illustrated explanation and proofs, pp. 44–48](../Capsule-JEPA.pdf) · [Prediction boundary](../../../AIDR/10-seal-messages-before-recombination.md) · [Plan](../../../nextstep.md) · [Reproduce](#reproduce)

A load and a surface each get a three-bit message before they meet. An opening uses their messages and a command to predict a future vector. Suppose two loads have different effects on foam. If the writer assigns them the same code, any common opening will treat them identically. We ask how the writer can keep the difference that matters.

**Finding.** In two separate finite studies, no learned teacher passes its stated comparison. In the second study, changing the routing of new objects protects a rare interaction even when all training centroids and codes stay identical. The direct cross score works with independent measurements and fails under shared interference. This is a result on constructed vectors with planted binary factors. No physical outcomes or new sensor fits enter.

## A learned distance

[Protocol](PROTOCOL.md) · [Observed inputs](panel.py) · [Training](learn.py) · [Forecast digests](forecasts.json) · [Scores](scores.json) · [Evaluation](evaluate.py)

Train the three-bit rank-five [JEPA](../model.py) to predict a detached encoding of future measurements. Its teacher is an exponential moving average (EMA) of the shared encoder. The primary method penalizes disagreement of support changes in two online views and protects variance. We extract a local distance from the teacher's repeated signatures. To isolate writing, all methods deploy the same ridge opening with different dictionaries. The network stays out of inference.

Six worlds each contain twelve objects per role. Training observes 112 pairs at three commands. In each layout two four-by-four blocks are unseen at all commands. Test both blocks at two new commands, then replace both roles with previously unseen objects without refitting. Reuse the six worlds across two layouts, bases and noise regimes. A rotation carries no new evidence. Report the mean of each world's maximum Euclidean double-change error. Lower is better. Preserve each block, signed support RMSE, rare-coordinate error and the fraction falling below half the true signed amplitude.

| Independent noise, new objects | Local | Ordinary EMA | Regularized EMA | Best competitor |
| --- | ---: | ---: | ---: | --- |
| Separate bodies | 4.694 | 4.963 | 4.685 | 4.548 direct predictor |
| Separate bodies, rotated | 4.694 | 5.356 | 5.021 | 4.666 frozen target |
| Shared bodies | 4.178 | 4.489 | 5.100 | 3.754 mean |
| Shared bodies, rotated | 4.178 | 4.584 | 4.001 | 3.754 mean |

**Decision.** The primary method loses all four comparisons. It changes 321 of 1,152 packet indices under rotation over the full design. The direct cross metric changes zero. Index labels are ordered by the first member of each fitted group, so this measure includes relabeling. The nonlinear augmentation also changes under rotation. We do not attribute every difference to the loss.

[Proposition 28](metric_path.py) permits checking a continuous blend of local and learned distances. The minimum over 159,027 groupings per role is a lower envelope of affine costs. New assignments add another envelope. We sealed each interval before scoring. Among 268 joint open intervals across the primary panels, none passes all requirements in even one setting. The two endpoints match the neighboring intervals. Isolated interior ties are excluded. Choosing a common weight after seeing the answers reduces the four-setting mean from 4.436 locally to 4.245. Choosing a separate weight per case reaches 3.824. These are privileged diagnostics.

## Protecting one binary feature

[Follow-up protocol](PARTITION.md) · [Implementation](protect.py) · [Forecast digests](gate_forecasts.json) · [Results](gate_scores.json) · [Reader audit](protect_score.py)

A separate six-world design hides two binary distinctions in each rotated four-vector. One controls a clean interaction on 1/16 of pairs. Another drives a measurement artifact. The output is also rotated. Recover the local affine binary cuts and rank candidate pairs using only noisy training observations. Protect the chosen local value by grouping within each class and assigning future inputs within that class. A dictionary can divide its eight centers unequally. The packet carries just its index. The experiment also tests a reserved bit, protection of both cuts, and the same cut selection using fixed and learned targets.

| Independent noise, new objects | Worst, separate | Lost, separate | Worst, shared | Lost, shared |
| --- | ---: | ---: | ---: | ---: |
| Local grouping | 3.731 | 52.8% | 3.932 | 52.8% |
| Protect by mean | 4.196 | 8.3% | 4.020 | 11.1% |
| Protect by direct cross score | 3.955 | 0% | 3.774 | 0% |
| Protect by regularized EMA | 3.871 | 16.7% | 3.860 | 16.7% |
| Protect both | 4.423 | 0% | 4.211 | 0% |

Here “lost” means a retained signed amplitude below half the truth on a nonzero rare contrast. Each layout evaluates 216 such contrasts over six worlds, with shared objects and commands. An independent population replaces both roles. Weights, codes and comparisons were locked before opening clean results. These scores cannot be compared numerically with the first study because the world law changed.

- **Selection.** The direct cross score, frozen target and ordinary EMA select the right feature pair in 10 of 12 independent-noise panels each. The regularized EMA selects it in eight and fails both primary comparisons. Both layouts miss the same world under direct crossing. The correct signed amplitude happens to survive there. The zero loss rate supplies no universal guarantee.
- **Failure under shared noise.** Direct crossing chooses the decoy in all twelve shared-noise panels. The lost fractions rise to 52.8% and 55.6%. Protecting both features still retains all the rare contrasts. It can cost more on overall interaction error.
- **Where the benefit occurs.** Across both noise regimes all 24 sets of centroids and every known code for direct crossing equal local grouping. Only 30 of 576 new assignments differ. The comparison reuses worlds. This isolates an effect of routing on these points.
- **Conditional guarantee.** Proposition 29 requires each protected value to be determined by its local message on the full product. With correct protection the smallest reader-to-truth amplitude ratio over the knot audit is 0.645. Between knots the ratio is a convex combination of endpoint ratios. This requires the planted positive response and correct routing. The audit uses the true output direction after scoring.

## Perturbed attributes

[Proposition 30](../Capsule-JEPA.pdf) · [Implementation](robust.py) · [Distances and assignment counts](robustness.json)

A retrospective extension ranks binary labelings by the smallest input perturbation making them affine. The third smallest distance separates the two desired cuts from the remaining 2,045. Assuming two exact unit-gradient binary cuts in the clean design, the sufficient radius for retaining both labels with a least-squares classifier on the specified new points has minimum 0.0767 and median 0.1750 across twelve dictionaries. The same bound applies to the spectral norm of the calibration perturbation and the Euclidean norm of each new point's perturbation. These are input units. The extension covers classification only. Which cut controls the outcome, where centroids move, and how the reader responds remain separate questions.

## Cost and data format

Three bits use one padded byte per role. Both four-dimensional dictionaries cost 512 bytes total and the common float64 reader costs 4,800. Two dense metrics add 256 bytes. One affine split per role instead adds 80 bytes, or 160 for two. A writer evaluates local tests and up to eight centroid distances. The opening reads two centroids and interpolates ridge predictions. No object ID, hidden partner or target response is sent. Counts exclude program code, runtime workspace and the calibration computations. The JEPA has 3,866 trainable parameters plus 1,096 in its teacher. Each fit uses 96 Adam updates. The metric comparison uses six fits per panel and the second uses four, including the trained model with a fixed target.

The compact JSON files name the fields in `metrics` and list methods in `arms`. Entries in `records` follow these orders. The `summary` objects retain means for all methods under both noise regimes. `right_pair` uses the correct cut pair retrospectively. `unpacked` uses uncompressed attributes. Neither competes for the primary decision. Individual forecasts are reconstructed from the seeds and verified by digest. Results on one CPU stack can differ bitwise on another.

## Related methods

The repeat cross product has precedents in [cross-validated distance estimation](https://doi.org/10.1371/journal.pcbi.1005508). Related questions arise in [functional quantization](https://arxiv.org/abs/0811.3617), [constrained clustering](https://doi.org/10.1007/s10462-024-11103-8) and [action-conditioned JEPA diagnostics](https://arxiv.org/abs/2608.12939). The finite results concern precommitted messages, later assignment and interaction error. Priority and general transfer remain open.

## Reproduce

Linux, Python 3.12, NumPy 2.3.5, PyTorch 2.8 CPU and ReportLab 4.4.10 for the figures. Start at the repository root.

```bash
set -eu
cd capsule/architecture/reliability
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -m unittest -q test_reliability
out=$(mktemp -d)
python freeze.py "$out/metric"
cmp "$out/metric/forecasts.json" forecasts.json
python evaluate.py "$out/metric" > "$out/scores.json"
cmp "$out/scores.json" scores.json
python protect_freeze.py "$out/gate"
cmp "$out/gate/gate_forecasts.json" gate_forecasts.json
python protect_score.py "$out/gate" > "$out/gate_scores.json"
cmp "$out/gate_scores.json" gate_scores.json
python robust.py "$out/gate" > "$out/robustness.json"
cmp "$out/robustness.json" robustness.json
python plots.py
```

See the [parent build instructions](../README.md#reproduce) for the note. The [next test](../../../nextstep.md) separates reliable observations from a nuisance repeated across readings.
