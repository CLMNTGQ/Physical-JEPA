# Encoding a response to future partners

**A 16-bit support message can preserve a change of load more accurately when it encodes a response curve. The body message still fails on a new coupled mechanism.**

[Derivation and prior work](THEORY.md) · [Initial design](DESIGN.md) · [Curve design](CURVE.md) · [Scores](results/curve_scores.csv) · [Reproduction](#reproduction)

## What changed?

The earlier [capsule experiment](../README.md) measured how well a short message retains the original JEPA forecast. This follow-up holds the body message fixed and changes what the support remembers. The writer estimates how a support would respond to 17 possible body masses before it knows the actual partner. It reduces this curve to two bytes. A separate two-byte body message selects a location on the curve at opening.

One prediction takes four bytes. Comparing two supports takes six bytes because they share the body. The shared encoder, readout, reference data for estimating the mass ratio, quantizer and curve grid are additional costs. This version predicts a scalar effect at 200 ms. The original model can also predict trajectories. The 16-bit comparison makes no claim about full trajectory retention.

![On both panels encoding a response curve reduces error compared with quantizing a context before applying the same operator.](comparison.svg)

The left panel compares compressed answers with the same mathematical operator at full precision. It measures displacement per unit launch speed, in milliseconds. The right panel compares predicted changes against simulated outcomes, in millimeters. The original JEPA and the calibration controls are reported below.

## Results at 16 bits per object

D is the displacement on support A minus that on B. Replace the body while keeping A and B fixed. The score is RMSE in mm of the predicted **change in D** at 200 ms. Each panel has two blocks of 192 previously exposed families. They share families, observations and commands. The six neural fits are averaged in squared units. The donor permutation couples examples. These are descriptive development results.

| Body and support method | Mixed single mass | Mobile second mass |
|---|---:|---:|
| Assume no change | 0.367 | 0.352 |
| Original JEPA forecast from two sealed contexts | 0.471 | **0.262** |
| Apply the mass operator after decoding the same contexts | 0.227 | 1.145 |
| Estimate the response curve before compression | 0.134 | 0.854 |
| Weight curve errors by changes of partner | **0.123** | 0.827 |
| Weighted curve with a calibrated body catalogue | 0.092 | 0.162 |
| Calibration catalogue on both roles | 0.007 | 0.007 |

**Isolate the support encoder.** Compared with applying the mass operator after decompression, the weighted curve reduces change error by 45.9% on mixed and 27.8% on mobile. The same body proxy and bit budget are used in each pair. The reduction holds in both blocks (49.5% and 42.8% on mixed, 29.8% and 26.2% on mobile). The corresponding endpoint RMSE decreases from 1.237 to 0.491 mm and from 2.409 to 2.216 mm. The operator changes the physical readout of frozen JEPA contexts. No neural weights were updated in these comparisons.

**Isolate the weighting.** Compared with the ordinary curve, weighting improves change RMSE by 8.4% and 3.2%. Endpoint RMSE rises from 0.446 to 0.491 mm and from 2.211 to 2.216 mm. On the [17-anchor fidelity check](results/fidelity.csv), weighting lowers the RMS error of differences by 36.1% and 24.2% while increasing the RMS error on isolated responses by 32.8% and 39.1%. This tradeoff is the direct consequence we wanted to test.

**Keep the original JEPA comparison visible.** The weighted curve still loses to the original JEPA on mobile, 0.827 against 0.262 mm. Replacing only the body proxy with a fitted reference catalogue cuts the curve error to 0.162 mm, retaining identical support bytes. The catalogue knows the four possible equations including the unseen coupling, an important prior that the normal arm lacks. A fully structural predictor is stronger still.

**Attribution remains open.** With the same operator and weighted coding, the fixed-teacher control scores 0.106 mm on mixed and the matched direct encoder scores 0.632 mm on mobile. Both beat the corresponding JEPA context. These data support a claim about what the message preserves. They do not establish an advantage specific to JEPA, an end-to-end ultra-encoder or a state-of-the-art result.

## Why the rule matters

1. **The sign can reverse.** In an [analytic comparison](results/signs.csv) of 128 matched spring-only families at 200 ms, changing stiffness range at high mass reverses the sign of the load effect in every case. The exact solution agrees with the guide on the original pairs to within 0.000001 mm. This isolates an extrapolation problem. It cannot establish the cause of the network's error.
2. **The physical operator works locally.** On the two linear laws the 16-bit change errors fall from 0.547 to 0.150 mm and 0.518 to 0.166 mm. Both beat zero change in each block. The nonlinear threshold case rises from 0.315 to 0.322 mm. The coupled case rises to 1.145 mm. On mobile the nearest-neighbor estimator infers an average ratio of 0.794 against a true mean of 1.297. Even with full precision it estimates 0.782. The [operator derivation](THEORY.md) includes the discrete implementation correction and tests.
3. **Canceling a shared response was unstable.** The [two-message estimator](COMMON.md) with a relaxation correction gives 0.279 mm on uncompressed mobile sensor traces. Applied to the 16-bit JEPA contexts it gives 2.562 mm. Estimates of the same mass from the two options disagree by 0.370 in ratio RMS. Reject this method at the tested rate.
4. **Computing the curve before quantization helps.** It avoids reconstructing two detailed traces to answer one fixed-horizon question. The weighted objective explicitly pays for losing distinctions between possible partners. The linear speed scaling and the mass inferred on an unfamiliar rig remain limitations.

## Scientific decision

Retain the response-curve codec as a **candidate mechanism** and the original model as a comparison. The new support codec passed its within-operator test. The complete system failed the generalization and JEPA attribution tests. There is no change to the original primary endpoint, the manuscript or the walking hold.

The next discriminating experiment is a controlled change of **reference rig** at fixed body, with independent measurement noise. First test whether the permitted observations identify the same body across rigs. Fit only on training families and compare a body-only estimate, a calibrated reference, a simple direct encoder and a genuine action-conditioned JEPA with a response-difference objective. Predefine the admissible reference information, test split, physical margins and failure criteria before generating new outcomes. If the observations cannot separate mass from apparatus dynamics, report that bound before further training.

## Reproduction

From this directory, the [script](verify.sh) uses the source study's Python 3.12.16, NumPy 2.3.5 and PyTorch 2.8.0+cpu environment. The quick tests use NumPy. Full regeneration checks the original packet manifest, rebuilds predictions separately from scoring and compares every CSV. Different CPU libraries may affect byte-level comparisons. Matplotlib 3.10.8 is optional for the figure.

```bash
python -m unittest -v
bash verify.sh
python figure.py
```

With a matching previous run, pass two absolute directories to the script, first the mode_test models with their predictions archive and then the sealed forecasts from the original capsule study. This skips regenerating the original fits. The packet comparison remains mandatory.

| Evidence | Files |
|---|---|
| Physical composition | [Model scores](results/scores.csv) · [Fits](results/fits.csv) · [Ratio estimates](results/ratio.csv) · [Hashes](results/frozen.csv) |
| Common response | [Model scores](results/paired_scores.csv) · [Fits](results/paired_fits.csv) · [Hashes](results/paired.csv) |
| Functional coding | [Model scores](results/curve_scores.csv) · [Fits](results/curve_fits.csv) · [Hashes](results/curve_hashes.csv) · [Fidelity](results/fidelity.csv) |

In the tables, bits 0 means uncompressed. The model named interventions is the frozen difference-loss JEPA encoder. The sensor_jepa row uses sensor values, with the original sensor-side allocation for a quantized body. The catalogue arm is a separate structural control. Only the oracle_mass row receives actual mass from the evaluator. It is excluded from all deployable comparisons.
