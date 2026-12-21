# 3. Run the first mechanics studies on reduced systems

Date: 2026-12-21

## Status

Superseded by [ADR-0005](0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md)

## Context

An initial reference problem needs known latent interactions, matched actions and computable information limits.

## Decision

Study finite worlds, grasping and prescribed stance, then extend the controlled comparison to disk, platform and spring mechanics. Keep their source and results in their original historical setting.

## Consequences

These systems isolate identifiability and decoder failures. They cannot validate the response of an articulated walking robot. The old experiments remain available for reproducing historical claims.

**Evidence and related documents**

- [research/problem.md](../research/problem.md)
- [8037514 · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/803751411467c721f227af65d64f2634d6a71e66)
- [64f4a53 · 2026-12-16](https://github.com/CLMNTGQ/Physical-JEPA/commit/64f4a537e8537b9c5c95322e9ff96bc14c6dffe1)
- [91bec1e · 2026-12-17](https://github.com/CLMNTGQ/Physical-JEPA/commit/91bec1e3b6deddc4916d8a2ca2ead14c57698d90)
