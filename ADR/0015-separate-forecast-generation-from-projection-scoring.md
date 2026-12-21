# 15. Separate forecast generation from projection scoring

Date: 2026-12-21

## Status

Accepted

## Context

The forecast must use the history of one world. The evaluator needs the two possible futures to measure what changes when the tile changes. The model weights and family archives are larger than the rows needed to verify the decomposition.

## Decision

Run the frozen model on each material variant separately. Form the signed effects only in the evaluator. Save a projection table by family, action, horizon and width and a compressed per-fit table of paired estimates. Verify them in a second script that does not import the simulator or the network. Keep the 18 existing benchmark files unchanged.

## Consequences

The small tables support an independent arithmetic check. Regenerating sensor inputs or proving the inference boundary still requires the source archive or a simulation replay. A true-future projection cannot enter a planner.

**Evidence and related documents**

- [Design](../research/projection-design.md)
- [Scorer](../experiments/microduck/projection_audit.py) and [row check](../experiments/microduck/projection_check.py)
- [Data and software manifest](../research/projection-manifest.json)
