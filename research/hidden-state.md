# What can a history reveal about a new contact?

28 December 2026 · [Protocol and four hypotheses](hidden-state-design.md) · [Evaluation boundary](../ADR/0020-separate-material-and-state-evidence.md) · [Earlier robot audit](centred.md)

**A history helps identify the state of a particular support only if it carries information about that preparation.** A second obstacle appears even when motion after contact is visible. Two trajectories may differ reliably at fixed load, yet their difference may be hard to interpret at another load. These are development diagnostics. No JEPA was trained, no study targets were generated and no robot transfer follows.

## 1. A conditional error floor

A synthetic reference tool presses a material by 5 mm for 400 ms and releases it for either 100 or 1,000 ms. Position and velocity at the query are both zero. The internal Maxwell displacement in mm after resting for u milliseconds is

$$r(u)=5(1-e^{-400/800})e^{-u/800}.$$

A separate body reference supplies nominal force 7 or 9 N. Multiply by command 1 or 2. Under the memory law the instantaneous, quasistatic compression x in mm solves

$$F=1.1x+0.9(x-r)+2.5\max(0,x-7.9).$$

Remove the last term to disable the extra spring. Remove the middle term for the synthetic relaxed elastic control. These idealized controls omit inertia and impact. The filter integrates a piecewise constant indentation over the last 1,400 ms and inverts the known force law. A second implementation bisects the same force balance from the analytical initial condition.

For two equally likely compressions a and b compatible with identical evidence, the squared-error optimum predicts their midpoint. Its RMSE is half their absolute separation. We enumerate these possibilities separately by force and command and then pool squared errors.

| Preparation link, extra spring on | Best with 100 ms (mm) | Best with 400 ms (mm) | Best with 1,400 ms (mm) | Full filter assuming shared state (mm) |
| --- | ---: | ---: | ---: | ---: |
| Shared | 0.235875 | 0 | 0 | 0 |
| Independent | 0.235875 | 0.235875 | 0.235875 | 0.333577 |
| Reversed | 0.235875 | 0 | 0 | 0.471749 |

The optimal columns know the link and the two legal preparations. At 400 ms the record distinguishes the two source histories in this finite design. In the independent case, even knowing the source state perfectly leaves the target preparation equally uncertain. Under reversal the correct rule can infer the opposite preparation. The assumption of a shared state doubles the RMSE relative to the midpoint. For comparison, resetting memory to zero gives 0.519312 mm in all three rows. The synthetic elastic null has zero error. With the extra spring disabled the independent floor is 0.263818 mm.

**Mechanism check.** With memory enabled and the extra spring active, only the 18 N combination crosses the gap. This changes the slope of compression with respect to the stored state, reducing the separation between the two preparations. Greater mechanical complexity need not increase observability. The known-law filter already solves the linked noiseless case. It supplies a simple explanation any future learned model must address.

[Code](../sweep/hidden_state.py) · [All summaries](../sweep/hidden/analytical.csv) · [All cases](../sweep/hidden/analytical_cases.csv)

## 2. Can a reference motion distinguish preparation across loads?

The [Démiurge fixtures](https://github.com/CLMNTGQ/Demiurge/blob/main/LADDER-DESIGN.md) use a guided mass and a guided articulated leg. These are separate dynamic simulations. Their elastic control matches the instantaneous stiffness of 2,000 N/m. The synthetic elastic control above uses the relaxed 1,100 N/m spring. Never pool the two.

The checker consumes the [pinned evaluator tables](https://github.com/CLMNTGQ/Demiurge/tree/main/results/ladder). The 288 traces start from rest at 5 mm clearance. First contact begins between 25 and 35 ms. In every rest pair, trunk travel is identical through 20 ms. Only the evaluator sees the post-contact trajectory. The label is the short or long preparation of the same material.

| Cutoff | Guided mass, resolved pairs | Mass reader | Articulated leg, resolved pairs | Leg reader |
| --- | ---: | ---: | ---: | ---: |
| 0 ms | 0/12 | 50.00% | 0/12 | 50.00% |
| 20 ms | 0/12 | 50.00% | 0/12 | 50.00% |
| 60 ms | 6/12 | 83.33% | 0/12 | 58.33% |
| 120 ms | 4/12 | 64.58% | 5/12 | 59.03% |
| 600 ms | 12/12 | 66.67% | 7/12 | 64.58% |

- **Paired travel.** For the memory law, each of 12 cells per level combines a reference payload, a drive and a spring setting. At the stated instant require a common nonzero sign across all steps and each rest difference larger than the largest same-rest spread across steps. This measures trunk displacement and numerical separation. Démiurge separately tests plate compression with an additional engineering margin.
- **Single trajectory.** Classify the complete travel history up to each cutoff by distance to short- and long-rest mean trajectories. For each query, use templates from the other two payloads at a different resolution. Fix the fixture, pulse and spring setting. Labels are available for the templates only. Each percentage averages 144 classifications across the three held loads, six step directions, two rest labels, two pulses and two spring settings. Reused trajectories are dependent. Ties receive half credit. The elastic twins give 0/12 and 50% everywhere.
- **Failure at extreme loads.** At 600 ms the mass reader reaches 100% on the middle 35 g load and 50% on each extreme (0 and 95 g). The leg reader reaches 93.75% on the middle load and 50% on each extreme. Pair separability and transfer test different questions. This simple reader's failure is not an impossibility bound for all readers. No cutoff was selected.

[Checker](../sweep/ladder_audit.py) · [By cutoff and load](../sweep/hidden/ladder_summary.csv) · [Paired cases](../sweep/hidden/ladder_pairs.csv) · [Reader by step](../sweep/hidden/ladder_scores.csv)

## Review decisions

- **29 December · H1 and H2.** Retain the preparation link as an explicit control. Before claiming that a model predicts the current hidden state, identify a legal source observation linked to it. Otherwise target the response averaged over launches and report the remaining ambiguity.
- **2 January · conditional on instrumentation.** Check whether estimating body load from a separate reference helps normalize the response. Compare a load-only normalization, a fitted mechanics filter and the unchanged reader. Preserve both held extremes, all cutoffs and the elastic null. A lower error only on the middle load fails transfer.
- **5 January · conditional on simulation.** Check H3 and H4 with the registered two-load, two-support, two-launch designs, including disabled spring and memory controls. Keep the eight commands and the primary signed floor effect. Require repeatability above step sensitivity for Γ and R and audit source access separately.
- **12 January · review only.** Consider the [cross-launch ablation](../AIDR/0024-test-centred-interaction-alignment.md) only after qualification, observable sources and a powered comparison. The [frozen JEPA](centred.md) still lacks an advantage. Information acquired after movement belongs to the decision study under its own cost and timing rules.

## Follow-up on the two fixtures

The [pre-contact speed check](body-reference.md) implements the load compensation comparison above. Preserve the initial failure and compare the two rules together. The [ramp control](ramp-control.md) separately checks what the exact material parameters can explain.

## Reproduce

Run `bash sweep/verify_hidden.sh` from the repository root for synthetic controls and offline tests. To independently regenerate the full fixture diagnostics, pass the directory containing the pinned `samples.csv` and `runs.csv` as its sole argument. No simulator checkout is imported. The checker rejects altered inputs. Full robot archive reproduction remains separate in the [historical audit](centred.md).
