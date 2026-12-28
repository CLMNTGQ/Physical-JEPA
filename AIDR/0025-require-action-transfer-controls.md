# 25. Distinguish reading the load from forecasting a different movement

28 December 2026 · Accepted for development controls · Training on hold

## Context

A [single posture](../research/body-sensors.md) carries load information when the command is matched. Switching reference commands breaks the raw distance calculation. The strongest comparison therefore needs to account for the response to the command as well as payload.

## Decision

Keep a single matched posture, a full joint history, direct copying of the movement change and blind reference forecasts as separate controls. For an unseen movement, block every sample of that movement on the query body and separate observation, template and outcome resets. Report the privileged exact-load interpolation separately. For any future JEPA comparison restrict all methods to the same legal source library and withhold the query pair from every fitted component. Labelled or paired calibration templates in the current diagnostic are evaluator privileges.

## Consequences

The [forecast comparison](../research/body-forecast.md) gives no consistent benefit from the longer observation window. It does not justify a change to the encoder, target or objective. Keep the [model proposal](0024-test-centred-interaction-alignment.md) conditional on numerical qualification, repeatability and legal inputs. A joint-angle improvement cannot substitute for the signed travel endpoint.
