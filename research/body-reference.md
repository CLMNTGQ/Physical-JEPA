# Separating body load from support preparation

28 December 2026 · [Protocol](body-reference-design.md) · [Initial failure](hidden-state.md) · [All cutoffs and controls](../sweep/body_reference.csv)

**One pre-contact speed measurement removes much of the error at the two extreme payloads on these fixtures.** A simple combination of reference trajectories can explain the original reader's failure. The preparation itself remains ambiguous until contact if the support is reset independently.

## One measurement, two questions

Measure trunk speed after 20 ms under a known 4 N drive, before the earliest contact at 25 ms. We use a separate elastic reference with the extra spring disabled. At fixed level, load and integration step the driven speed is identical across both materials, both rests and both spring settings. This measurement is sensitive to body load without requiring the payload label in the calculation.

For two available loads with speeds v₁ and v₂ and reference trajectories y₁ and y₂, predict each rest template by

$$w=(v-v_1)/(v_2-v_1),\qquad \hat y=(1-w)y_1+w y_2.$$

Use the same weight for both preparations. Keep extrapolation outside the source range. Compare with equal weighting and with the exact added mass replacing velocity. The evaluator matches the material, pulse, spring setting and fixture. The two available payloads use a different numerical step from the held case.

- **Recognition after contact** uses the actual query path through the cutoff and selects the nearest predicted template. Its accuracy cannot be claimed before movement.
- **Prediction before contact** uses only the separate body measurement and the source templates. The forecast averages the two templates for an independent preparation. Report the error in trunk travel against each realized future. A separate diagnostic grants the preparation label.

## Results at 600 ms on the relaxing plate

| Fixture | Held payload | Recognition, equal → speed | Mean forecast RMSE, equal → speed (mm) | Mean forecast RMSE, exact mass (mm) |
| --- | ---: | ---: | ---: | ---: |
| Mass | 0 g | 50% → 100% | 0.534 → 0.180 | 0.175 |
| Mass | 35 g | 100% → 100% | 0.204 → 0.176 | 0.174 |
| Mass | 95 g | 50% → 100% | 0.635 → 0.187 | 0.176 |
| Leg | 0 g | 50% → 91.67% | 0.750 → 0.301 | 0.302 |
| Leg | 35 g | 93.75% → 100% | 0.326 → 0.306 | 0.306 |
| Leg | 95 g | 50% → 85.42% | 0.856 → 0.345 | 0.352 |

Each row covers 48 dependent comparisons across two pulses, two spring settings, two rests and six ordered resolution pairs. The speed rule improves both measures on both extremes at each level. The exact mass yields identical recognition at 600 ms. At 0 and 20 ms every rule still gives 50% on every load. The elastic twins give 50% throughout. Earlier cutoffs and the results with disclosed preparation remain in the table linked above.

## Decision

Retain this simple comparator when testing recombination. A separate measurement of the body can correct a load-dependent offset even if it says nothing about the particular preparation. The rule uses ideal velocity, known fixture conditions and labelled templates. No sensor noise, independent population or novel material has been tested. These development results do not establish that the same information is available from the walking robot's joint and inertial history. No JEPA was evaluated.

Next check whether a permitted body reference on a verified robot preserves this information across independent launches. Compare with a mechanical filter and a direct predictor before attributing a residual to representation learning. Keep signed walking distance primary.

Run `bash sweep/verify_hidden.sh ../Demiurge/results/ladder` from the repository root with the [pinned evaluator files](https://github.com/CLMNTGQ/Demiurge/tree/main/results/ladder). The [scorer](../sweep/body_reference.py) checks the contact boundary and reference invariance. [Tests](../sweep/test_body_reference.py) verify the original reader, complete comparison grid and negative controls.
