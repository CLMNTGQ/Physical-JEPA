# 4. Represent observations as a graph of load and scene pairs

Date: 2026-12-21

## Status

Accepted

## Context

A bag of observations hides which interactions link the target body to the target environment. Repeated and partially shared histories can be mistaken for independent ones.

## Decision

Represent each observed pair as an edge. Provide the ordered path to the model. Reserve the queried edge for the evaluator. Encode distinct, shared, repeated and duplicated routes separately.

## Consequences

The reader can inspect precisely which physical evidence changes. The model receives the path order, so storage permutation alone cannot establish learned graph traversal.

**Evidence and related documents**

- [experiments/microduck/bank.py](../experiments/microduck/bank.py)
- [experiments/microduck/memory.py](../experiments/microduck/memory.py)
- [dd6d1ad · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/dd6d1ad431e71371842e625f8c4b218779dc2353)
- [b954b0f · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/b954b0f1869fcba8eafd765d78c97f9c3419252a)
- [431ef52 · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/431ef52afda50f950ff587e2f3dfced9e9db3a80)
- [5f49d71 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/5f49d71317a85b6c58c004a89d6c01a6d4c8b25c)
