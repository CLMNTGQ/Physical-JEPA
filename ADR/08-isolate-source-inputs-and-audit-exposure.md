# ADR-08 · Enforce holdouts across every preparation stage

Development contract · synthetic checks only · 27 December 2026

## Context

Holding out a named pair at inference misses aliases, calibration leakage and shared reset ancestry. A different name can still denote the same physical branch.

## Decision

Resolve canonical loads, surfaces, commands, reset ancestry and integration settings from the simulator manifest. Exclude every held combination from fitting, normalization, target updates, readouts, tuning and calibration. Fit any adapter on the permitted block only. Verify logged reads, multiplicity, trace digests and clocks against the declared plan before assembling a single candidate.

## Consequences and review

Reject shared ancestry, ambiguous aliases and incomplete coverage. Synthetic checks cannot certify an incomplete access log or physical acquisition time. Revalidate against actual provenance before a live pilot. The robot hold continues.

## Evidence

[Exposure contract](../sweep/pilot_contract.py) · [Manifest checks](../sweep/pilot_manifest.py) · [Adapter controls](../sweep/test_response.py) · [Synthetic tests](../sweep/test_centred.py)
