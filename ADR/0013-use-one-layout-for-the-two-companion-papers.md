# 13. Use one layout for the two companion papers

Date: 2026-12-21

## Status

Accepted

## Context

Each manuscript used a different page size, title system and section treatment. Readers could miss the difference between forecasting and acquisition.

## Decision

Use identical local copies of the series style, reciprocal links on page one, common section and caption typography, and the same simulation header and footer. Number the studies by logical reading order. Preserve their original scientific dates and evidence.

## Consequences

Each checkout builds independently from its paper directory. Changes to the common style need a byte comparison and two clean builds. The numbering establishes no chronology or transfer of weights.

**Evidence and related documents**

- [paper/series.sty](../paper/series.sty)
- [paper/main.tex](../paper/main.tex)
- [paper/README.md](../paper/README.md)
