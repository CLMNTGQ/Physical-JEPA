# Can the histories reveal the extra spring?

29 December 2026 · Post hoc feasibility audit · [Earlier one-body bound](fixture-ident.md) · [Frozen diagnostics](mode-latent.md)

At 0.15 m/s, **all weak traces coincide** under the two threshold settings in all five modes. At 0.50 m/s every family separates the two settings on the body reference and each support reference. These are the same 384 families across conditions. No evaluation split or independent replication is added.

| Link | Smallest peak separation at 0.50 m/s (mm) | Weak-only RMSE floor over queries (mm) | Weak-only floor at 0.60 m/s (mm) |
| --- | ---: | ---: | ---: |
| Absent | 6.630 | 1.452 | 2.122 |
| Locked | 4.118 | 0.858 | 1.288 |
| Mobile 35 | 4.407 | 0.979 | 1.462 |
| Mobile 140 | 4.385 | 0.965 | 1.440 |
| Mobile 560 | 4.311 | 0.925 | 1.384 |

The energy bound in the earlier guide extends here because the extra link stores nonnegative elastic energy and its dampers dissipate energy. The secondary body starts at rest. The weak reference stays below 10 mm. With equal probability of each threshold law and all other parameters fixed, both laws induce identical weak observation distributions. The conditional mean of their two signed answers minimizes squared error, leaving one quarter of their squared separation. Average this over the empirical families and commands and take the square root. Any uncertainty in the remaining parameters can only increase the optimal weak-only risk under this prior.

For the fast reference, take the largest absolute displacement difference across time, then the minimum over families and roles. Additive noise cancels in the paired simulation. These gaps exceed the 0.05 mm noise standard deviation, but distinguishing fixed-parameter pairs does not establish identifiability with unknown mass and stiffness. The lower bounds apply to weak-only evidence. The full model also sees the fast traces, so its score cannot be compared to this floor as a measure of efficiency.

Run `python research/threshold_access.py` from the repository root. [Source](threshold_access.py) uses the frozen draw definitions and never fits a model. The next question is whether a predictor uses the informative evidence to estimate the magnitude of the signed effect across commands once the hidden switch can be distinguished.
