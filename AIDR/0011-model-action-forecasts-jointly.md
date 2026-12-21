# 11. Model action forecasts jointly

Date: 2026-12-21

## Status

Accepted

## Context

A controller compares actions available from the same world. Independent marginal forecasts discard covariance relevant to that comparison.

## Decision

Encode each edge with a shared MLP, read paths with a 32-dimensional GRU and combine memories by normalized command-conditioned weights and a log sum. A common four-dimensional Gaussian draw drives all eight action forecasts. Train the principal models with energy loss and a mean-error term.

## Consequences

The covariance is restricted to four factors. Explicit disagreement, a pooled direct network and a conditional neural process test different assumptions. A marginal Gaussian objective weakly constrains the latter model’s cross-action dependence.

**Evidence and related documents**

- [experiments/microduck/train.py](../experiments/microduck/train.py)
- [experiments/microduck/evaluate.py](../experiments/microduck/evaluate.py)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
