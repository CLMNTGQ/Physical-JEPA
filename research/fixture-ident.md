# Which observations reveal the extra spring?

29 December 2026 · [Protocol](fixture-ident-design.md) · [Inverse solver](../fixtures/ident_inverse.py) · [Summary](../fixtures/ident_results/summary.csv)

**The full histories support precise prediction if the four candidate equations are known. With only weak launches, different support laws can give identical observations and require different predictions.** Separating these cases matters when diagnosing a learned predictor. Additional model capacity cannot recover a hidden distinction that never changes the observations.

## What information did the solver receive?

Three separate experiments expose the test body on a reference support and the two supports on a reference body. The solver matches these noisy histories against fixed simulation tables, refines each estimate once with local linear least squares and simulates each new body and support combination at the requested speed. There is no statistical training, measured target trajectory or query-time calibration. All forecasts use a **strong structural prior**. The four equations, reference settings, parameter bounds and coupling mechanism are known. In particular, the coupled equation is in the solver's catalogue even though it is absent from the learning set.

The primary metric is RMSE in mm of the signed displacement difference A minus B at 200 ms, pooling the three query speeds and all 192 families per panel. The zero column predicts no effect. The full histories contain 25 displacement readings through 500 ms at both source speeds, 0.15 and 0.50 m/s. The weak setting removes the faster launch. The early setting keeps both launches but ends at 60 ms.

| Development panel | Zero | Full | Weak | Early | Weak with level supplied |
| --- | ---: | ---: | ---: | ---: | ---: |
| In distribution | 5.099 | 0.023 | 1.967 | 1.962 | 0.049 |
| New mass and stiffness combination | 4.863 | 0.031 | 1.772 | 1.320 | 0.060 |
| Additional coupled mass | 1.932 | 0.022 | 0.053 | 1.048 | 0.053 |

The main solver infers one shared law from the three histories. With full access it selects the correct law on every draw and beats zero in both 96-family halves of every panel. The crossed panel gives 0.039 and 0.019 mm on its two halves. Estimated mean absolute errors there are 0.34 g in mass, 0.19 N/m in stiffness and 1.20 ms in relaxation time for the two laws using memory. The weak solver misses the extra spring in all 64 crossed threshold cases. Its 3.068 mm error on that subset exceeds 2.968 mm for zero. The same issue does not arise throughout the coupled panel. These are development results. The crossed and coupled draws share physical parameters and noise.

A **post hoc information check** estimates the law for each support separately, using only the body history and that support's history. This matches the observation boundary of a learned prediction more closely. Full-history RMSE stays the same to the precision shown, including 0.03075 mm on the crossed panel. Early error rises to 2.214 mm there. Always distinguish this [separate estimate](../fixtures/ident_results/single.csv) from the joint evidence in the table. Both grant the full equation catalogue.

## A fixed pair that cannot be distinguished

For the [prespecified pair](../fixtures/ident_results/collision.csv), mass is 0.55 kg, stiffnesses are 340 and 300 N/m, and both relaxation times are 0.16 s. The two possible laws differ only by a spring that engages beyond 10 mm. With launch speed v the initial kinetic energy bounds the displacement magnitude by v times the square root of mass divided by stiffness. The relaxation branch stores nonnegative elastic energy and dissipates energy. At 0.15 m/s this bound is at most 8.67 mm for all three reference experiments. The two laws therefore produce identical weak histories. Adding the same distribution of sensor noise preserves equality in distribution.

| Query speed (m/s) | Effect without extra spring (mm) | Effect with extra spring (mm) | Minimum RMSE for this pair (mm) |
| ---: | ---: | ---: | ---: |
| 0.24 | 0.8285 | 0.8285 | 0 |
| 0.42 | 1.4498 | 1.4760 | 0.0131 |
| 0.60 | 2.0711 | 2.3315 | 0.1302 |

With equal prior probabilities, any answer based only on these weak histories has mean squared error at least one quarter of the squared difference between the two correct answers. The midpoint attains that bound given both candidate answers. The faster reference launch changes the maximum observed separation between the two laws to 7.83 mm.

## Post hoc extension to matched families

After seeing the weak solver fail on the crossed threshold subset, we replayed **each of the 192 crossed physical draws twice**, once under each memory law. This counterfactual comparison changes the target population. It assigns the two laws equal probability for every draw and excludes the memoryless case. It does not provide a bound on the original three-law table or on full access.

All 192 pairs have exactly matching weak reference trajectories in the numerical replay. Every pair differs under the faster reference launch, with a separation of at least 14.59 mm at some sample. Pooling one quarter of the squared differences in the correct answers over draws and commands gives a **weak-only RMSE lower bound of 1.402 mm** under this two-law prior. The bound at 0.60 m/s alone is 2.048 mm. Even an estimator given the true mass, stiffness and relaxation times would face this limit if the extra spring remained hidden.

The same 192 equalities hold when reducing the integration step from 2 to 0.25 ms. The pooled bound changes from 1.402008 to 1.402002 mm. This is a finite numerical check. The energy argument above applies to the fixed example. [Paired inputs and answer differences](../fixtures/ident_results/paired.csv) · [Evaluator](../fixtures/ident_pairs.py)

## Decision

Keep equation inversion as a structural control. These observations are sufficient for a solver that knows the candidate laws. The further question for a learned model is whether it can infer the response from adequate evidence without the correct law catalogue. Use the paired weak histories as a negative control and compare predictions after the stronger source is restored. The 2 January 2027 review should distinguish the benefit of the added observation from that of the architecture. No robot qualification or decision about paid sensing follows.

## Reproduction

Run from the repository root with NumPy 2.3.5. The [checks](../fixtures/ident_test.py) cover exact grid recovery, independent inference, both observation masks, partner exclusion, the paired lower bound and aggregate scores. Per-family tables retain the [in-distribution](../fixtures/ident_results/iid.csv), [crossed](../fixtures/ident_results/cross.csv) and [coupled](../fixtures/ident_results/coupled.csv) errors. The coupled and crossed family numbers identify matched rows.

```bash
cd fixtures
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v ident_test
out=$(mktemp -d)
python ident_check.py "$out"
python ident_pairs.py "$out"
python ident_single.py "$out"
diff -r ident_results "$out"
```
