# Which properties survive the frozen source encoder?

29 December 2026 · Independent diagnostic plan before reading or scoring any replication forecasts · [Previous guide](fixture-learning.md)

## Question

A successful forecast on a guide with an additional moving mass may come from compressing a smooth displacement curve, without learning a special representation of the mechanism. Test two distinct hypotheses. First, physical properties are more accessible to a linear reader of the online source codes of the difference-loss JEPA than to the same diagnostic on raw histories, randomly initialized codes or the encoder trained against a fixed target. Second, the frozen predictor responds usefully to physical changes in its source evidence. A linear probe alone cannot establish that the predictor uses a property.

## Information boundary

Use the replication's 384 development families. The ten conditions per family are the five link settings (absent, locked, mobile with secondary stiffness 35, 140 or 560 N/m) crossed with the threshold switch. Each predictor call uses the mass reference and one support reference at 0.15 and 0.50 m/s. The other support is scored independently. Use both support roles with equal weight. Only displacement histories and commands reach the frozen model. No diagnostic weight or parameter estimate is returned to it. Preserve all six training seeds. No new world-model training, parameter search or confirmation families.

## Linear accessibility

Fit centered ridge regressions with a fixed identity penalty of 1 after per-coordinate standardization from the diagnostic fit block. Fit on the first 192 families and score on the other 192, then reverse roles. All conditions and both materials of one family stay together. Decode each property from the concatenation of four source traces or their individual codes. Compare raw input, a random encoder at initialization, the frozen online encoder of a fixed-target learner, and the frozen online encoder of the EMA learner. Use the same feature transformation and solver across representations. Repeat with training labels randomly reassigned to families and condition indices inside the fit block. Preserve both material rows together in this null. A positive held-block score absent on this null is evidence of linear accessibility under the sampled distribution. Require improvement over each comparator on both blocks before calling accessibility stronger.

- Regression targets are primary mass in kg, stiffness in N/m, relaxation time in seconds, and the slowest oscillatory frequency in Hz of the corresponding linearization around rest. Use the smallest positive imaginary part of the continuous generator eigenvalues divided by 2π, before threshold engagement. Include the relaxation state. Include secondary coordinates only when mobile. This is a linearized frequency, independent of the threshold setting.
- Binary targets are a mobile secondary body (against both locked and absent) and sampled engagement of the extra spring during the strongest query (switched on and x above 10 mm on at least one of the 25 scored samples). This second label uses a future only in the evaluator. Threshold the linear output at 0.5. Report held-block R² and absolute error for continuous targets, balanced accuracy for binary labels. Damping coefficients are fixed and cannot support an independent damping probe.

## Functional checks

Compare the signed effect (A minus B in mm, 200 ms, three query speeds) on paired worlds. Swap frozen source codes between locked and mobile at 140 N/m with the threshold unchanged. Separately swap the threshold off and on with the link unchanged. For these paired changes retain all original family parameters, nuisance draws and noise. Replace either all codes, only the body, only the materials, only the slow histories or only the fast histories. Swapping all codes must reproduce the donor output, and a self-swap must preserve predictions. Partial swaps can be physically inconsistent. They measure sensitivity only.

For a matched physical change, compare the predicted shift in signed effect against the true shift. Score both the error of this shift and the zero-shift baseline, pooling squared errors across speeds and seeds before the square root. Require lower shift error than zero on both blocks for evidence of useful response. A changed answer alone does not qualify. If the learned target fails to beat the fixed target in both blocks, reserve attribution to EMA. All effects are development diagnostics. Retain the primary comparison even if a diagnostic looks favorable.

At the 2 January 2027 review check the source boundary and grouping. On 5 and 8 January examine forecast replication and attribution independently. On 12 January decide whether the evidence warrants a new replication. No test here covers a change of command midway through a movement.
