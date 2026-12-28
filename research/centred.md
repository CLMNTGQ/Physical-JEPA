# Which load effects distinguish commands on another launch?

27–28 December 2026 · [Design](centred-design.md) · [Code](../sweep/interaction.py) · [Results](../sweep/interaction/centred.csv)

**Only a reader with the actual sensor trajectory of the scored launch improves on zero.** A change of launch removes this advantage. These historical data have a [motor friction error](../sweep/MOTOR-AUDIT.md). They cannot qualify a corrected simulation.

At 1,600 ms, measure forward travel on tile 0 minus travel on one of tiles 1–11 for each command. Subtract the 15 g effect from the 120 g effect to obtain Γ. Subtract the mean Γ across eight commands to obtain R. A common shift disappears even when it depends on payload. Keep the signed floor effect primary.

| Input to the fixed reader | R error on matching launch (mm) | R error on other launch (mm) |
| --- | ---: | ---: |
| Zero interaction | 3.568 | 3.568 |
| Actual future sensors | 2.776 | 4.572 |
| Random projection of actual future | 4.566 | 5.060 |
| EMA target on actual future | 4.856 | 5.424 |
| Forecast from source histories | 3.617 | 3.617 |
| Forecast with body edge masked | 3.568 | 3.568 |
| Forecast with floor edge masked | 3.568 | 3.568 |

The three actual-future rows are evaluator diagnostics with information unavailable at the first forecast. The source-only forecast is identical across the two launches by construction. The mean squared error difference relative to zero is +0.352 mm² for that forecast, with a paired pointwise 95% interval of [+0.054, +0.768]. Both family blocks have positive differences. For raw sensors the corresponding differences are −5.023 mm² [−8.318, −1.949] on the matching launch and +8.176 mm² [+4.858, +12.248] on the other launch.

Root mean squared errors pool the 32 exposed families, 11 non-null tile comparisons, two launches, eight commands and applicable fits. The [reader design](interaction-design.md) excludes four cells at each fit, with the original model and its normalization frozen. Percentile intervals use 5,000 resamples of whole families conditional on the fitted readers. No independent confirmation. [Family errors](../sweep/interaction/centred_families.csv) · [Individual fits](../sweep/interaction/centred_scores.csv)

The [manifest checks](../ADR/0019-project-crossing-factors.md) and [loss check](../AIDR/0024-test-centred-interaction-alignment.md) use synthetic records. No weights changed. The [representation diagnostics](intact-sadl.md) separate action recognition from physical accuracy. The [engineering screen](https://github.com/CLMNTGQ/Demiurge/blob/main/CONTACT.md) separately checks whether the reference commands reach the material.

Run `bash sweep/verify_interaction.sh --cache /path/to/verified/futures` at the repository root with the [frozen environment](../sweep/README.md). With pinned historical assets, substitute `--assets /path/to/assets` for the cache option. For synthetic and archived unit tests only, run `python -m unittest -v test_pilot_contract test_centred` from `sweep/`.
