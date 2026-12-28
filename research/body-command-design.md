# Does a load signature survive a change of command?

28 December 2026 · Post hoc follow-up after the [matched-command audit](body-sensors-design.md), specified before computing cross-command scores. The earlier analysis found that a single posture can identify load when the command is fixed. This check asks whether a reference from one movement can be used under another. It can fail because the action shifts posture, or because each action changes the direction of load response.

Keep the primary 200 ms pre-contact cutoff, both the complete ten-sample joint history and its last observation. Compare 5 → 2 and 2 → 5 separately. Use the same three exposed engineering seeds and opposite integration steps for reference and query. Each direction has 36 dependent comparisons per view, with balanced loads and both step directions. Never compare a query with itself. No fitting, rotation alignment, window search or post-contact observations.

For each query, use templates from the other command on a different seed. Compare three fixed conditions.

- **Matched.** Reproduce the original same-command rule at the query command.
- **Raw.** Replace those templates with the other command, preserving the reference seed and step.
- **Translated.** Use the sole third seed and the reference step to obtain an unloaded reference in both commands. Apply the difference (query command minus template command) to all templates. This extra control consumes two additional unloaded body measurements and assumes their identity is known. Its role is to test whether a common additive command offset suffices.

Evaluate three-way nearest label and unbounded projection onto the 0–95 g segment exactly as before. No 35 g observation enters the projection direction. Also compute the cosine between the 95-minus-0 joint response at the reference command and at the query command, on the same reference seed and step. Use all six reference seed and step combinations. Leave degenerate directions undefined and count them.

Require above one-third recognition at each query seed and in each step direction, RMSE below the constant mean baseline and 35 g RMSE below the midpoint baseline, in **both** command directions before calling a given rule reusable in that view. Preserve each test separately. A failure limits this fixed decoder only. A successful shift still consumes extra observations. Keep the walking study, reduced fixtures and any decision problem separate.

Before computing any scores, add the settled posture at 0 ms as a negative control for a change of command. All three conditions must have exactly the same predictions before a command has been assigned. Abort on disagreement. This posture remains an evaluator-only measurement.
