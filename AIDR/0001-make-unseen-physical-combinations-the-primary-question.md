# 1. Make unseen physical combinations the primary question

Date: 2026-12-21

## Status

Accepted

## Context

High planning accuracy can arise from the goal distribution or decoder while the world model has learnt little about physical interactions.

## Decision

At the first decision fix the weights and allow no transition, calibration or probe on the target load–scene pair. Evaluate action-conditioned futures directly. Treat planning regret as a separate readout.

## Consequences

A useful model must transfer evidence from other interactions. A better cost decoder alone cannot establish the central claim. New target feedback belongs to the companion study.

**Evidence and related documents**

- [AGENTS.md](../AGENTS.md)
- [research/direction-a.md](../research/direction-a.md)
- [5fdad36 · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/5fdad367b205004035471ca5056a25b8a688268a)
- [19ca51c · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/19ca51c05885566a80c9401fb6260ac360a1a165)
