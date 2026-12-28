# Can simple mechanics predict the delayed contact?

28 December 2026 · [Development protocol and amendment](ramp-control-design.md) · [MuJoCo fixtures](https://github.com/CLMNTGQ/Demiurge/blob/main/LADDER.md) · [All errors](../sweep/ramp_control.csv)

**Yes, given the exact load and the material law.** With 95 g of added mass, the relaxing support engages the extra spring after 4,156.25–4,157.50 ms in MuJoCo. A reduced model predicts 4,158.375 ms without fitting. A delayed threshold crossing by itself offers little evidence for a learned advantage on this fixture.

This is a post hoc diagnostic. The ramp outcomes were known before designing the first two controls. The third adds documented damping after observing the timing error of the second. We kept both earlier controls. The simulator supplies the scoring targets only. These references use privileged parameters unavailable to the robot. No JEPA or learned baseline was fitted or evaluated here.

## What the controls know

Each control receives the exact weight, half-cosine loading schedule, spring setting, material coefficients and initial rest state. The same predictions apply to the guided mass and the articulated leg. They ignore foot contact, link geometry and inertia. With compression z in metres, internal displacement r, threshold switch b and positive part [·]₊, the damped model solves

$$16\dot z=F(t)-kz-k_m(z-r)-2500b[z-0.0079]_+,\qquad 0.8\dot r=z-r.$$

The relaxing guide uses k = 1,100 and kₘ = 900 N/m. The elastic references set kₘ = 0 and k to 1,100 or 2,000 N/m. The single-state balance removes the viscous force and solves for z algebraically. The static balance also removes the memory term. We integrate at 0.125 ms and repeat at 0.0625 ms. Halving the step changes event time by at most 0.0625 ms and sampled compression by less than 0.000022 mm.

## What each term explains

These are maxima across the complete grid. Each model gets all 12 eventual engagements and all 96 non-engagements right. Timing uses the 12 matched events. The label count uses three scheduled readings on each of 108 paths. Fixtures and numerical resolutions are dependent controls.

| Force balance | Wrong labels / 324 | Worst onset error (ms) | Max error at 600 ms (mm) | At 2,400 ms | At 8,000 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static | 12 | 3,626.75 | 2.999448 | 0.885367 | 0.019153 |
| One internal state | 0 | 32.25 | 0.127115 | 0.014443 | 0.000617 |
| Internal state and damping | 0 | 19.25 | 0.150661 | 0.001578 | 0.000054 |

The static model predicts engagement at 530.75 ms for both compliant guides carrying 95 g. The one-state model delays the relaxing guide to 4,125.25 ms. Adding viscosity reduces its largest timing error to 2.125 ms. On the purely elastic 1,100 N/m guide the damped prediction is 546.75 ms against 527.50–532.50 ms observed. Damping worsens that onset and the worst early compression error. Only the damped control stays inside both descriptive tolerances of 20 ms and 0.5 mm everywhere.

## Decision for the prediction study

Keep the signed floor effect at 2,400 ms as primary. In this slow loading experiment the relaxing guide crosses **after** that endpoint. Extending the horizon to find a stronger result would answer a different question. Under [impact](https://github.com/CLMNTGQ/Demiurge/blob/main/LADDER.md) every enabled setting engages. Neither loading path establishes a load-dependent threshold in walking.

The next discriminating comparison should infer body and material response from permitted separate reference interactions alone. Compare a calibrated mechanical filter, direct regression and the JEPA with identical observations, commands and held combinations. Keep the true material, launch and threshold labels with the evaluator. If the preparation is independent, score the conditional average and report the [ambiguity bound](hidden-state.md). Require reproducibility across launches and steps before any learned comparison. No change to model architecture or training authorization.

## Reproduce

From the repository root run `bash sweep/verify_ramp.sh ../Demiurge/results/ramp/runs.csv` with the [exact input table](https://github.com/CLMNTGQ/Demiurge/blob/main/results/ramp/runs.csv). The [scorer](../sweep/ramp_control.py) verifies the input digest, enumerates the grid and regenerates all three controls. [Tests](../sweep/test_ramp_control.py) check the closed-form static onset, force balance, table identity and event accounting.
