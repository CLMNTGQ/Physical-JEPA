# When does the source history reveal the extra spring?

29 December 2026 · Cycle 22 engineering review · [Previous audit](../research/threshold-access.md) · [Evidence](sources.csv)

**The first fast sample is uninformative.** At 40 ms the two laws give different displacements in every matched family. A single noisy history can still be ambiguous. This audit holds all other physical parameters fixed. It reuses the same 384 development families in every condition, without fitting or introducing further draws.

| Fast history through | Number of readings per trace | Smallest peak gap on one trace (mm) | Minimum distance in noise SDs for a body and one support |
| ---: | ---: | ---: | ---: |
| 20 ms | 1 | 0 | 0 |
| 40 ms | 2 | 0.08573 | 2.555 |
| 100 ms | 5 | 3.32984 | 122.357 |
| 500 ms | 25 | 4.11801 | 488.896 |

For each row, use the 1 ms solver. Take the peak absolute on/off displacement gap through that time per trace, then the minimum over all families, modes and individual roles. The final column measures the Euclidean separation d between the two possible mean histories divided by 0.05 mm, minimized across families, modes and the two legal role combinations. Each combination contains a body trace and exactly one support trace. The weak 0.15 m/s traces coincide across the two laws for the entire 500 ms, so they contribute zero to this conditional distance. The fast launch uses 0.50 m/s.

With two known mean vectors, equal priors and independent Gaussian noise of this standard deviation, projecting onto their difference leaves two unit-variance Gaussians d apart. A midpoint threshold has error Φ(−d/2). At 40 ms the **worst** such pair gives **10.07%** ideal error with the legal combination. This is a calculation for one noisy packet, distinct from differencing two simulator runs with shared noise. At 100 ms even the smallest conditional distance is large. Unknown mass, stiffness and relaxation may mimic a switch. This remains open.

The study normally supplies the entire history. These shorter prefixes check timing only. They cannot establish that JEPA uses the information, predict the value of the other study's two bits with 1.5 mm noise, or qualify MicroDuck sensors.

## Checks and reproduction

[Code](audit_sources.py) reconstructs the six clean references jointly and adds the original noise to verify every recorded 2 ms study input against the frozen generator. The five 500 ms separation minima agree with the archived values at published precision. Halving the integration step leaves every separation count unchanged. Across all samples the maximum change in either a clean trace or the signed on/off contrast is below 0.000849 mm. The 0.01 mm check is a numerical review threshold, separate from a statistical detection criterion. Both solvers use the same equations. This is a refinement check, with no independent physical validation.

Run from this directory using Python 3.12 and NumPy 2.3.5. The [tests](test_sources.py) regenerate the CSV in a temporary directory, check role isolation and prevent future samples from reaching earlier cutoffs.

```bash
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_sources
```

All rows are evaluator diagnostics. The next comparison should vary the nuisance parameters within the existing grid and ask whether a different law can generate a similar packet and a different signed answer.
