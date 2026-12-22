# 17. Separate candidate prediction from response fitting

23 December 2026

## Status

Accepted for development

## Context

The source observations of a candidate are legal at test time. Two future launches on the target would reveal information that a first crossing cannot supply.

## Decision

Fit the adapter on the opposite family block, omitting the complete evaluation load. Compute floor centering only on training data. Apply a fixed transform to a single candidate at a time. Form effect errors in the evaluator after both predictions. Test invariance to other queries and to omitted labels.

## Consequences

This limits the claims to a development comparison. The original weights do not inherit the new holdouts. No new simulator trajectory, test family or switched-command forecast is introduced.

[Access checks](../sweep/test_response.py) · [Design](../research/response-design.md)
