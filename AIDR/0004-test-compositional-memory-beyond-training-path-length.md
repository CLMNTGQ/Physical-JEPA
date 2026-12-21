# 4. Test compositional memory beyond training path length

Date: 2026-12-21

## Status

Accepted

## Context

A predictor can succeed on familiar three-edge patterns without productively using more distant evidence.

## Decision

Train on three-edge paths and test three, five and seven edges without fine-tuning. Keep the earlier matrix, additive, recursive and direct comparisons in their original domain. For MicroDuck use a shared recurrent path reader and mask the last informative record.

## Consequences

The historical matrix model missed the primary comparison. On seven walking edges masking the final record slightly improved mean raw error. Restoring known order after a storage permutation tests indexing only.

**Evidence and related documents**

- [research/composition-lock.md](../research/composition-lock.md)
- [results/microduck/relocation.csv](../results/microduck/relocation.csv)
- [results/microduck/mean.csv](../results/microduck/mean.csv)
- [b954b0f · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/b954b0f1869fcba8eafd765d78c97f9c3419252a)
- [dccec9a · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/dccec9a4490780679afe985486f1e8182ffed2de)
- [481d120 · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/481d120705f4141bb5c6bc23a42ef29bbec055d4)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
