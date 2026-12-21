# 5. Distinguish repeated from independent evidence

Date: 2026-12-21

## Status

Accepted

## Context

Agreement can reflect a common physical error across paths. Treating every repeated sample as independent could make an interval too narrow.

## Decision

Compare an exact copy, a fresh reset along the same route, partial overlap and disjoint routes at equal record count. Preserve an explicit disagreement feature and rotate it between families in a control.

## Consequences

Observed differences depend on overlap and physical regime. The prior locked comparison did not demonstrate general superiority. On MicroDuck the disagreement control remains a baseline.

**Evidence and related documents**

- [research/evidence-lock.md](../research/evidence-lock.md)
- [results/microduck/mean.csv](../results/microduck/mean.csv)
- [b38fea1 · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/b38fea1091a323dbb4730f5f937342cf4b3c8c2c)
- [0b884df · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/0b884dfb8a59fbf45d7943331078de278d53e2da)
- [431ef52 · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/431ef52afda50f950ff587e2f3dfced9e9db3a80)
- [2d8b2f3 · 2026-12-18](https://github.com/CLMNTGQ/Physical-JEPA/commit/2d8b2f31595a354ff173d9fc2c53b7276a7821d6)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
