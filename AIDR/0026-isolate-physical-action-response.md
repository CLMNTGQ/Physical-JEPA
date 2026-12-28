# 26. Isolate the predictor contribution to the physical action response

28 December 2026 · Accepted for development evaluation · [AIDR-0025](0025-require-action-transfer-controls.md)

## Context

The candidate command enters both the latent predictor and the selection of a linear reader. [Removing command variation from the predictor](../research/command-routing.md) leaves nearly all of the observed variation of the decoded action gaps. [Global reweighting](../research/amplitude.md) cannot recover the primary deficit even with answers available.

## Decision

For any future comparison with command-specific readers, hold them fixed and intervene separately on the command in the predictor. Compare correct commands to the mean and to all cyclic mismatches. Keep a direct endpoint baseline using the same evidence. Evaluate the signed floor effect first, then the change in action gaps and its dependence on load. Distinguish forecast error, teacher accessibility and agreement across launches. Never calibrate using the scored families. Privileged distances are diagnostics only.

## Consequences

Require consistent effects across independent blocks and meaningful gains in physical units to support a predictor claim. An effect that is present with the predictor averaged cannot by itself support that attribution. No new model, data release, target change or training. Retain the original five JEPA exports and their readers.
