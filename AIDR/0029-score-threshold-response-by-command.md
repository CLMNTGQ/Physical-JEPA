# 29. Score threshold response by command

30 December 2026 · Development diagnostic complete · [Earlier decision](0028-compare-signed-and-frozen-targets.md)

## Context

The earlier exploratory audit found nearly equal pooled errors for the difference-loss JEPA and Gaussian kernel when the nominal mobile guide gained a threshold spring. A predictor could respond to stronger evidence yet estimate the change poorly at specific commands.

## Decision

Use the original forecasts from a body and one support observed on reference partners. Compare the change in signed displacement at 200 ms separately for each speed, then the fastest minus slowest change. Pair each of the 384 families across conditions. Preserve both 192-family blocks. Check every archived data-only forecast against its hash and verify the weak and strong source swaps. Average squared errors across fits before computing RMSE in mm. Require lower error than predicting no change in both blocks for a useful response. Compare against all simpler predictors and plain JEPA in every setting.

## Consequences

The candidate clears the zero-change and fixed-teacher checks across all modes, speeds and contrasts. It leads all controls in both blocks on three of fifteen individual commands across modes and one of five speed contrasts. The nominal mobile contrast favors the kernel. A post hoc omission check shows some rankings depend on initialization. Keep the direct signed network and both kernels. Do not select commands, change the primary, or restart training on this evidence. A broader test needs an independently motivated reason for the simpler forecasts to fail and a prospectively fixed comparison. The guide provides no walking qualification or evidence for paid exploration.

## Evidence

- [Protocol](../use23/DESIGN.md) and [post hoc checks](../use23/AUDIT.md)
- [Findings and reproduction](../use23/README.md), [implementation](../use23/commands.py) and [scores](../use23/commands.csv)
