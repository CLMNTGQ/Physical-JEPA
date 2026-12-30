# ADR-02 · Represent experience as a graph of observed pairs

Representation contract · 21 December 2026

## Context

An unordered bag hides how a body and support connect through reference pairs. Repetition can also inflate the apparent number of independent interactions.

## Decision

Represent a measured body–scene pair as an edge. Provide ordered paths while reserving the query edge for evaluation. Distinguish exact copies, repeated routes with fresh resets, overlapping paths and disjoint routes. Preserve their provenance for analysis.

## Consequences and review

Path order is supplied to the model. Reordering storage alone cannot demonstrate learned traversal. Revisit the representation when adding an observation role or changing what constitutes independent evidence.

## Evidence

[Bank construction](../experiments/microduck/bank.py) · [Path reader](../experiments/microduck/memory.py) · [Dependence controls](../research/evidence-lock.md)
