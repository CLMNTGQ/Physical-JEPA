# 21. Separate forecast generation from matched mechanical tests

29 December 2026 · Accepted for controlled development

## Context

The earlier coupled comparison combined a new local force and a moving mass. Forecast errors on this combined intervention cannot identify a sensitivity to the second coordinate.

## Decision

Preserve the local force with a locked link. Compare to a mobile link using the same families, noise and actions. Generate source-only forecasts before evaluating trajectories, mechanical changes and event times. Store per-fit forecast hashes and per-family losses. Keep the known-equation solver separate. Perform optional offline numerical checks against the [native guide](https://github.com/CLMNTGQ/Demiurge/blob/main/mode_test/README.md).

## Consequences

The [replication](../research/mode-transfer.md) can distinguish accuracy at a given time from predicting the effect of releasing the link. Matched draws support paired analysis. The repeated settings do not add independent families. Regenerate intermediate arrays locally. No new interface for walking.
