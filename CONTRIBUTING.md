# Recording decisions in Physical-JEPA

**Would reversing this choice change the architecture, the validity of a claim or the conditions for proceeding?** If the answer is no, record the work in its protocol or journal.

- Use [ADR](ADR/README.md) for durable component boundaries, interfaces, compatibility guarantees or qualification requirements.
- Use [AIDR](AIDR/README.md) for a binding choice about model inputs, objectives, comparisons or criteria for stopping or reopening a research claim.
- Put a hypothesis, alternative or proposed test in [the plan](nextstep.md) until a choice is made.
- Keep experiment settings, sweeps, observations, ablations and failures in the [notes](research/JOURNAL.md) or their linked reports. A negative result merits a decision only when it changes the acceptance rule, stops a line of work or establishes when it can reopen.

## When a decision changes

1. Check the current register first. Extend an existing rule when the new evidence leaves the choice intact. Cite a shared rule at its owner and keep the local checks here.
2. For a new decision use the register template. State the competing alternative, scope, consequence and reopening condition. Link the evidence and state the date and limitations.
3. Start each register at `01` and use consecutive numbers without gaps. Number ADRs and AIDRs independently. Match the file prefix, heading and index entry. For example, `01-example.md` has the ID `ADR-01` in the ADR register.
4. Check local and companion links and any affected documentation checksums. Preserve original score tables, protocols, exposure ledgers and release holds.
