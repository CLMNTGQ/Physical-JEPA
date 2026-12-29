# Does an unseen moving mass explain the gain?

29 December 2026 · Cycles 18–21, development only · [Starting point](../research/fixture-learning.md)

The earlier combined candidate failed. The individual JEPA with command and support differences won a coupled endpoint comparison after inspecting variants. The nine settings reused the same draws. Only 64 of the original 192 families compared the threshold law to that same law with coupling. Here we freeze one candidate and separate three claims. Does it predict the signed effect better? Does it predict the change of that effect when an internal mass becomes mobile? Does the learned target matter? No independent confirmation, robot data, transfer of policies or model selection.

## Fixed draws, interventions and chronology

Use the original parameter ranges and uniform draw scheme of oscillator-1. Refit once per seed on 1,152 fresh families (stream 271801), containing the same three quadrants and three single-mass laws. No high-mass high-stiffness training. Use two new 192-family blocks (271802 and 271803), high mass [1.15, 1.45] kg and stiffness [220, 340] N/m for each surface. Time constants are uniform on [0.04, 0.28] s. Both blocks are development sets. Keep families paired across all settings and hold measurement noise fixed. Fit only on training draws, serialize predictions from source observations, then score against complete futures.

Keep the six reference histories, 25 readings in mm at 50 Hz, launch positions and memory zero, independent Gaussian sensor noise of 0.05 mm, reference mass 1 kg and reference support 200 N/m with time constant 0.16 s. Launch velocities are 0.15 and 0.50 m/s for the references and 0.24, 0.42 and 0.60 m/s for forecasts. Exclude numerical settings, physical parameters, scored histories, target choices of other surfaces, law labels and split information from all data-only predictors. A and B have independent forecast calls in the sense that replacing either material leaves the opposite prediction unchanged. A shared ridge reader fits only training teacher codes.

Use the original mixed single-mass panel (levels 0–2 in equal numbers) and the original nominal coupled law as the two primary transfer tests. In addition, pair each draw across the following modes with memory present and the extra 260 N/m spring above 10 mm enabled and disabled separately.

| Mode | Additional force subtracted from the primary | Secondary dynamics |
| --- | --- | --- |
| plain | 0 | absent |
| locked | 95 x + v | fixed at zero |
| low, mobile, high | 95(x − y) + v − w | 0.45 w' = 95(x − y) + v − w − K y − 1.2 w, K = 35, 140, 560 N/m respectively |

Keep the original reference and all training settings. The locked and mobile comparison preserves the link spring and dashpot. Change the secondary grounding stiffness separately from primary mass to shift phase. Check signed answers at 200 ms at 2 ms and 1 ms integration. Require maximum change below 0.01 mm, with a separate native guide tolerance of 0.001 mm between fine clocks. An unresolved comparison stays on hold.

## Predictors and checks

Use seeds 1801 through 1806 for every neural model with shared 450-update schedules and batches. Keep the 25→64→32 encoder and shared predictor from the pilot. Preserve the same normalization, optimizer, variance term in JEPA runs and frozen linear reader. Log every seed. Compare the following.

1. Intervention JEPA, our candidate, and the same JEPA without the difference terms.
2. Frozen random target at the identical initialization with all other candidate choices unchanged. Freeze only the teacher, keep the context encoder trainable. For each embedding method also score the actual future teacher followed by its reader as a privileged diagnostic.
3. Direct neural prediction with and without both difference terms. Add a direct effects-only MLP with independent forecasts trained on signed error at the primary sample. Its absolute outputs and untrained times are not evaluated.
4. Zero change, linear ridge, Gaussian kernel ridge with training-median squared bandwidth and a signed-difference kernel with the same width and regularizer. The last uses the difference of two feature maps during fitting and independent predictions at test. No test-set tuning.
5. Separate structural control given each law and its coefficients except m, k and relaxation time. Use noisy histories and the original local inverse, separately per material. Do not rank it as a learned baseline.

Evaluate fixed-weight sensitivity to rotating body observations by three families inside each block and averaging command predictions. Report the true teacher reader error and latent diagnostics separately. A decodable quantity alone is insufficient evidence of causal use.

## Decision rules

Primary signed displacement is D = x(A) − x(B) at 200 ms. Average squared errors across commands and fits, then across families, before taking the square root. Require at least 5% lower RMSE than each non-JEPA data-only control on both transfer tests, lower error on each block and a positive lower bound on comparator minus candidate MSE. Also beat the plain JEPA. Require the candidate to outperform the frozen target with the same directional and paired checks before attributing a gain to learned target coordinates. Use 5,000 paired family bootstrap resamples after seed averaging, stratified by block, with descriptive pointwise 95% intervals. Record individual seeds and leave-one-seed-out sensitivity. No confidence statement about retraining from family resampling alone.

Mechanism tests use the locked/mobile pair separately for each threshold. Compare errors on D and on D(mobile) − D(locked). For a specific coupling claim require lower change error than the matched direct and ordinary kernel control, and a larger advantage on mobile than locked for both threshold settings. Preserve the signed-kernel comparison as an additional challenge. Report the change from plain to mobile too. A difference of errors can cancel a shared bias. No mechanism result can replace the primary screen.

Report the 160–240 ms window, full 500 ms, speed difference and full time profile. At each primary trajectory's first positive peak, first return through zero, first negative minimum and next positive crossing, compare predicted and observed A minus B at a common time selected by the evaluator on surface A only. Use linear interpolation of zero crossings on the 20 ms grid. Exclude absent events only from that event score, always report coverage. Include the longest tested elapsed time and use no outcome-selected time for inference. If gains do not persist across secondary settings and phases, restrict the conclusion to local prediction. Preserve all failures. No architectural rescue or new mechanism family unless these checks warrant it.
