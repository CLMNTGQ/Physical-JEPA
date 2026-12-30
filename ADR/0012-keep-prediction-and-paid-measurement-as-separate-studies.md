# ADR-0012 · Separate first forecasts from paid observations

Study boundary · First recorded 21 December 2026 · Reviewed 30 December 2026

## Context

A target-pair reading would invalidate a first forecast and can be legitimate evidence after a decision to move. A single shared outcome contract would obscure that distinction.

## Decision

Keep Physical-JEPA responsible for action-conditioned forecasts before any target experience. Probe-or-Step owns the timing and price of access and the correction decision. Keep distinct repositories, exposure ledgers and evaluation contracts. Shared conventions do not imply shared weights.

## Consequences and review

Any transfer requires compatible clocks, actions, packet semantics and independent evidence of decision value. Review the boundary before a controller uses a forecast in a correction branch.

## Evidence

[Prediction objective](../AIDR/0001-make-unseen-physical-combinations-the-primary-question.md) · [Decision ownership](https://github.com/CLMNTGQ/probe-or-step/blob/main/ADR/0011-separate-the-measurement-study-from-the-prediction-study.md) · [Development plan](../nextstep.md)

Original records · [ADR-0012](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0012-keep-prediction-and-paid-measurement-as-separate-studies.md)
