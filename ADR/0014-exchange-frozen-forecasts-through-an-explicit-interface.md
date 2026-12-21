# 14. Exchange frozen forecasts through an explicit interface

Date: 2026-12-21

## Status

Proposed

## Context

The companion planner needs conditional future readings and outcomes after the first movement. A fixed-action endpoint alone cannot represent that branching process.

## Decision

Propose a versioned forecast schema with common units, timestamps, admissible actions, joint sample identifiers and calibration provenance. Keep the evaluator-only state outside the input. Require compatible replay before considering shared code.

## Consequences

An interface test could reject a horizon or action mismatch before deployment. No package extraction, transfer of weights, or repository merger has taken place. Review both study-specific checks first.

**Evidence and related documents**

- [nextstep.md](../nextstep.md)
