# 7. Break the association between past and future materials

Date: 2026-12-21

## Status

Accepted

## Context

A reliable cue in the training population can fail despite an unchanged observable history distribution.

## Decision

Hold past records fixed and vary the probability of retaining the historical material. Weight losses on the two separately simulated futures. Compare learned prediction, ridge and privileged mixtures and preserve the earlier P1b stopping decision.

## Consequences

Switching between sessions is imposed by the evaluator. The learner cannot recover the new probability from unchanged histories alone. Extra error above an oracle needs a matched observable control.

**Evidence and related documents**

- [research/contact-protocol.md](../research/contact-protocol.md)
- [results/microduck/shift.csv](../results/microduck/shift.csv)
- [c5a6aa0 · 2026-12-18](https://github.com/CLMNTGQ/Physical-JEPA/commit/c5a6aa05b7331a3c0701fab788e548fedeabe9b1)
- [01bf347 · 2026-12-19](https://github.com/CLMNTGQ/Physical-JEPA/commit/01bf34742863465737914fc24063106a4e56c826)
- [45eb4c3 · 2026-12-19](https://github.com/CLMNTGQ/Physical-JEPA/commit/45eb4c303cf7b3ac7868242df282aeaeadbae280)
- [c4370d9 · 2026-12-21](https://github.com/CLMNTGQ/Physical-JEPA/commit/c4370d9b4c7d4086c0520d5d4e13a4fe0e720d35)
