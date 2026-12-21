# 1. Record architecture decisions

Date: 2026-12-21

## Status

Accepted

## Context

Both the renderer and the scorer depend on conventions spread across code, study plans and commits. An implementation change can silently alter what counts as an unseen interaction.

## Decision

Keep numbered architecture records here and model and evaluation choices in the parallel [AI register](../AIDR/README.md). Use the four sections of the [adr-tools format](https://github.com/npryce/adr-tools). Link replacements in both directions.

## Consequences

A reader can recover the source of a choice without inferring an approval date from a later result. Future changes require maintaining the index and the affected records.

**Evidence and related documents**

- [AGENTS.md](../AGENTS.md)
- [research/direction-a.md](../research/direction-a.md)
- [19ca51c · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/19ca51c05885566a80c9401fb6260ac360a1a165)
