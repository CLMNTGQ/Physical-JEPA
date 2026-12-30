# Reproduce the controlled replication

[Design](DESIGN.md) · [Forecast results](../research/mode-transfer.md) · [Diagnostics](../research/mode-latent.md) · [Interface](../ADR/0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) · [Model choice](../AIDR/0028-compare-signed-and-frozen-targets.md)

Use the repository checkout with the adjacent fixtures directory. CPU reference environment uses Python 3.12.16, NumPy 2.3.5 and PyTorch 2.8.0+cpu. From this directory run

```bash
sha256sum -c SHA256SUMS
python -m unittest -v
bash replay.sh
```

The replay fits six seeds concurrently, writes temporary checkpoints and predictions, checks forecasts and probes, and compares all saved CSV files. Exact byte equality may depend on the numerical libraries and CPU. To add the optional engineering comparison, pass an absolute path to the sibling Demiurge/mode_test/results directory to replay.sh. Across 7,000 samples the maximum deviation from native 0.125 ms trajectories was 0.000861 mm, rounded up. On the study draws 2 to 1 ms refinement changed D at 200 ms by at most 0.001212 mm, below the 0.01 mm limit.

- [Training](results/training.csv) records the six methods at four updates. [Fit hashes](results/fits.csv) cover the unrotated forecasts as little-endian float64 per method, condition and fit. The signed-only method uses only index 9.
- In the results, mixed with threshold 0 denotes the original three-law mixture. For all other panels the indicator switches the extra spring. Mobile means 140 N/m, low means 35 and high means 560. Each errors file stores per-family mean squared 200 ms errors. The same family appears under multiple conditions.
- In [changes](results/change.csv), positive gain means lower change MSE for the candidate. A positive advantage_shift means that the candidate gains more on the mobile endpoint than on its reference. The two quantities differ. Reader controls suffixed _true see actual outcomes.
- The [audit](audit.py) independently recomputes endpoint scores from frozen arrays and adds an exploratory threshold comparison. No evaluation labels reach a predictor.
