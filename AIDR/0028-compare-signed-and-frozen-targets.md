# AIDR-0028 · Require strong target and signed-effect controls before promotion

Controlled replication · superiority claim closed · First recorded 29 December 2026 · Reviewed 30 December 2026

## Context

Beating a single direct trajectory model does not isolate a contribution from a learned target. A simpler model can train directly on the signed quantity.

## Decision

Compare the learned teacher with a fixed copy at initialization and a trainable context encoder. Include ordinary JEPA, matched direct trajectories, a direct signed predictor and kernels. Distinguish an untrained random encoder from a trained predictor with a frozen teacher. Keep the known-law solver separate.

## Consequences and review

The tested candidate failed the broad comparison and the matched change test. Preserve the stop. Reopen only for a prospective comparison with a justified mechanism, matched evidence, agreement across blocks and a useful physical margin against each relevant alternative.

## Evidence

[Replication design](../mode_test/DESIGN.md) · [Transfer results](../research/mode-transfer.md) · [Representation controls](../research/mode-latent.md) · [Command audit](../use23/README.md)

Original records · [AIDR-0028](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0028-compare-signed-and-frozen-targets.md)
