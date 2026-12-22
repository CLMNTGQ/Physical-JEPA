# Does a change of floor alter the relative responses to two actions?

23 December 2026 · Development analysis written before computing these contrasts · [Source revision](https://github.com/CLMNTGQ/Physical-JEPA/commit/c11d7d37325c2a4f59acee3ac6e63d32a780f299) · [Earlier scores](../sweep/results/summary.csv)

## Hypothesis and alternative

The paired JEPA may predict how a floor change affects one action relative to another even if it misses the shift common to all actions. Direct endpoint regression may already recover those differences better. Subtraction may also amplify reset variation. Preserve the earlier primary, reader, model and endpoint findings. Only the new breakdown is prospective within this analysis. The development families, null commands 0 and 5, aggregate forecast errors and poor response amplitude are already known.

## Frozen comparison

- Use the historical two-tile archive for all 32 exposed families 320–351, three payloads, 12 A/B settings including A/A, two launches and eight constant commands. Use all 28 unordered command pairs. The horizon is 1.6 s. Keep failed walks. No fitting, simulation, model selection or new data. No Démiurge trajectories.
- Compare zero effect, ridge, the earlier sensor predictor, frozen random teacher, unpaired and paired JEPA and direct XY. Keep all available fits with seeds 62181–62185 for the five-fit models. These fixed predictions were made separately using only source walks. The evaluator alone pairs worlds, actions, launches and payloads.
- Let $d_a=x_{A,a}-x_{B,a}$, where $x$ is terminal forward position in mm. The target $d_a-d_b$ is the change in the command gap when changing tiles. Average squared errors equally over families, settings, launches and pairs, reporting the mean of per-fit RMSE values. Also report each fit, the worst pair by pooled error and the known null pair. Verify A/A exactly. Check that the eight-command MSE equals the MSE of the common shift plus $7/16$ of the all-pairs MSE.
- Evaluate the same all-pairs response at 120 g minus 15 g as an additional diagnostic of load dependence. Middle-load trials remain in the main breakdown. For each target report the launch cross-product and half the mean squared launch difference. Their sum recovers mean squared signal including reset variation. Interpreting the cross-product as repeatable power requires conditionally independent launches with equal conditional means.
- As in the [grid design](../sweep/DESIGN.md), average squared losses across fits and compare within family. Report gains against zero, ridge and direct XY in mm². Apply the same 5,000 family resamples, seed 72130001, to obtain exploratory one-sided 95% lower bounds via the maximum centered deviation over 36 settings, separately per model and comparator for the main pairs. The analogous pooled bounds cover one summary at a time. No simultaneous coverage across models or metrics. No tests on selected pairs.
- Cross-check the decision interface by comparing the available constant commands to the two 60-tick prefixes and eight 20-tick suffixes in each archived start. Report how many sequences exactly match the forecast's command sequence. Do not equate constant-command gaps with gains from changing a correction after a shared prefix.

## Decision

A positive pooled lower bound against zero would support a predictive signal on this development grid. Require positive pooled lower bounds against both ridge and direct XY as well before pursuing a relative-response advantage for this JEPA. If it fails, stop that claim, keep the simplest accurate control and localize the missing component before any larger training run. No criterion here replaces the original energy test or authorizes confirmation.
