# How long can two different systems look alike?

30 December 2026 · Cycle 23 · [Protocol](DESIGN.md) · [Decision](../AIDR/0006-bound-what-identical-histories-can-reveal.md) · [Forecast audit](../use23/README.md)

**At 40 ms, two physically different systems can hide an 11.25 mm difference in the answer. At 60 ms, the same systems are easy to tell apart.** This is a result for a controlled guide with Gaussian displacement noise. The frozen JEPA sees 500 ms of source history. Early ambiguity alone cannot explain its error on the full packet.

![The two Gaussian densities overlap after 40 ms and separate at 60 ms for the same selected pair](overlap.svg)

## A concrete limit on prediction

The task is to predict the signed displacement difference $D=x_A-x_B$ at 200 ms for a mass never tested on either support. The references come from that mass on a standard support and each support under a standard mass. Each trial starts from rest with a known initial velocity. The extra spring engages beyond 10 mm. The selected case has no secondary link.

| System at 0.60 m/s | Mass (kg) | A stiffness (N/m) | A relaxation (s) | B stiffness (N/m) | B relaxation (s) | D (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spring off, family 296 | 1.30081 | 321.628 | 0.26006 | 225.042 | 0.05289 | −19.602 |
| Spring on, closest match | 1.36500 | 313 | 0.04000 | 205 | 0.04000 | −8.355 |

This is a selected pair, with equal prior weight on its two members. At 40 ms an ideal classifier given both candidate means and all three noisy reference roles still makes **27.14% errors**. The best possible point prediction has **4.77 mm RMSE** for this pair. A predictor with less information cannot improve that two-world minimum. One more reading per trace brings the ideal classification error below 0.01%. The drawing shows probability densities after projecting onto the difference of the means at each cutoff. Zero marks the midpoint. The horizontal scale is the same in both panels.

The closest match uses a lower stiffness than the original high quadrant. Restricting the search to that quadrant gives a different example, family 196, with a gap of **11.24 mm**, ideal error **23.52%** and optimal RMSE **4.49 mm** at 40 ms. The grid touches parameter boundaries. Both calculations assume the two candidates and their prior are known. Neither estimates average error in the original evaluation population. The original task supplies no trial on the query pair.

## How often does the grid exhibit ambiguity?

Use both reference speeds and the full parameter grid at the 1 ms integration step. Each cutoff includes 384 previously exposed families × five link settings × two search directions. The 3,840 comparisons reuse the same families. Each search can pick a different match at each cutoff. The [fixed-pair check](results/fixed_pairs.csv) above keeps the selected parameters unchanged over time.

| Observed through | Ideal error ≥10%, fixed parameters | Ideal error ≥10%, unknown parameters | Also ≥1 mm apart on at least one command | Minimum distance in a single model call (SD) |
| --- | ---: | ---: | ---: | ---: |
| 20 ms | 3,840 | 3,840 | 2,942 | 0 |
| 40 ms | 0 | 3,839 | 2,727 | 0.825 |
| 60 ms | 0 | 0 | 0 | 7.062 |
| 100 ms | 0 | 0 | 0 | 41.779 |
| 500 ms | 0 | 0 | 0 | 265.249 |

Counts use the joint evidence, sharing the body trace once. The last column uses the less informative body plus **one** support, minimized over both supports. This distinction explains why the [earlier single-call test](../measurement22/README.md) had a worst-case 10.07% error at 40 ms even with parameters fixed. All single calls in the new 40 ms unknown-parameter search meet the 10% criterion. Joint comparisons with a gap of at least 1 mm occur in 1,337 of 1,920 searches in the first block and 1,390 in the second.

At 40 ms the fast-only grid yields 2,653 ambiguous comparisons with a large gap. Restricting both speeds to the high quadrant yields 2,733. Weak-only measurements coincide for both laws throughout 500 ms at fixed parameters. In that case the search returns the original parameters and 2,942 gaps reach 1 mm. The computation chooses neighbors by source distance alone. A close match need not maximize the gap, and the absence of a match cannot establish uniqueness over a continuum.

## A detector that does not need the mass or stiffness

For a fixed body and support with the extra spring disabled, displacement is linear in initial velocity. Use the actual reference speeds 0.15 and 0.50 m/s. At each sample project out that linear dependence,

$$
r_t=\frac{0.15 x_{0.50,t}-0.50 x_{0.15,t}}{0.05\sqrt{0.15^2+0.50^2}}.
$$

Noise is independent with standard deviation 0.05 mm per reading. Under the linear law the sum of squared residuals from one body and one support over $n$ sample times follows $\chi^2_{2n}$. Reject at the upper 1% **per packet**. No decision uses a true parameter. For a clean nonlinear mean the norm of the projection lower-bounds the distance to **every** linear response from these initial conditions. This one-way bound is independent of grid spacing. It does not resolve other nonlinear laws or identify the parameters within one law.

| Through | False positives, spring off | Detections, spring on | Lowest calculated power on exposed spring-on packets |
| --- | ---: | ---: | ---: |
| 20 ms | 70 / 3,840 | 70 / 3,840 | 1.00% |
| 40 ms | 30 / 3,840 | 84 / 3,840 | 1.90% |
| 60 ms | 20 / 3,840 | 3,810 / 3,840 | 98.33% |
| 100 ms | 25 / 3,840 | 3,840 / 3,840 | >99.99% |
| 500 ms | 20 / 3,840 | 3,840 / 3,840 | >99.99% |

These [counts](results/detector.csv) use the original noisy 2 ms solver packets. Here each column has 384 families × five modes × two support calls. This denominator differs from the joint search. The calls share body noise and all modes reuse noise. Never combine cutoffs as sequential tests. The post hoc [power calculation](results/power.csv) uses the noncentral chi-square survival probability with noncentrality equal to the squared norm of the clean projected mean. At 60 ms that norm is at least 5.709 in each exposed on-law call at 2 ms, and 5.711 at 1 ms, rounded to three decimals.

## Derivation and numerical checks

For equal priors, project the two Gaussian means onto their difference and divide by the noise SD. The resulting unit-variance means are $\pm d/2$, so the ideal classification error is $e=\Phi(-d/2)$. For answer gap $g$ and posterior probability $p$ of one system, squared loss is minimized by the posterior mean. Its conditional variance is $g^2p(1-p)$. Since $p(1-p)\geq\min(p,1-p)/2$, every point estimator has RMSE at least $g\sqrt{e/2}$. The largest such lower bound for the full-grid 40 ms two-speed search was **4.143 mm**. Numerical integration of the posterior variance gives the sharper 4.77 mm figure above. The two are different quantities.

- [Search](search.py) enumerates 181 masses and 2,025 stiffness–relaxation pairs per support, plus the exact original parameter for each role. Additive squared distance makes independent minimization exact for this Cartesian product. Fixed parameters win ties. Only [scoring](score_pairs.py) reads query outcomes. A same-law grid control measures discretization error. At 500 ms only 72/3,840 same-law grid comparisons meet the 10% criterion. The continuous true parameter would give zero distance by construction.
- [All 640 cells](results/summary.csv) include both clocks, both family blocks, strict sign changes, RMS gaps by query speed, and distance controls. [Example parameters](results/witnesses.csv) maximize the prescribed lower bound in each cell. Logarithms retain values too small for floating-point probabilities.
- [Refining the search](results/sensitivity.csv) from 2 to 1 ms changed 434/3,840 nearest matches at 40 ms with both speeds on the full grid. No 10% classification label changed, but **21** comparisons crossed the 1 mm threshold. The joint large-gap count rose from 2,720 to 2,727. [Individual disagreements](results/disagreements.csv) are retained for every setting.
- Holding the three selected examples fixed, [0.5 ms refinement](results/refinement.csv) changed any signed answer by less than 0.00013 mm and changed neither decision. An additional [adaptive calculation](check_pairs.py) integrates position, momentum and memory with DOP853 and recomputes the risk by a second integral. It checks the same equations in the one-mass cases. No hardware validation follows.

## Decision and replay

Close the claim that the full source packet hides the switch on this grid. The [frozen response errors](../use23/README.md) still depend on query speed. A detector cannot predict the magnitude of the signed effect. The early two-world risk cannot be subtracted from the 500 ms model errors, which involve different inputs and a different distribution.

Use Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 from this directory. The script checks the inputs and tables, runs six tests, then regenerates all eight CSVs in a temporary directory. Tiny floating-point differences can depend on the platform. The optional [figure](figure.py) uses Matplotlib 3.10.8.

```bash
bash verify.sh
python figure.py
```
