# 16. Share MuJoCo outcomes without a runtime dependency

Date: 2026-12-21

## Status

Accepted

## Context

The studies used the same robot with different starts, material settings and action menus. A distance-based value in one task could not justify a price in the other. The repositories must remain independently runnable.

## Decision

Pin the same robot, gait, BAM model, reset generator, surface grid, fork logic and evaluator schema in both repositories. Store compact, checksummed outcomes and independent scoring paths. Share the derived comparison tables by snapshot. Keep the two inference interfaces separate. Record all five goals, all tolerances and every price.

## Consequences

The six shared data files and joint evaluations are reproducible without the other checkout. Copies can drift, so compare the implementation and bank hashes before any future exchange. The 48 exposed families remain development data. No predictor or hidden measurement crosses the study boundary.

**Evidence and related documents**

- [Design recorded before integration](../sweep/DESIGN.md)
- [Interface, counts and checksums](../sweep/README.md)
- [Simulation](../sweep/integrate.py) and [joint evaluation](../sweep/joint.py)
