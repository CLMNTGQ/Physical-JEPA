# Physical-JEPA · Decision history

30 December 2026 · [Source revision 806d2f3](https://github.com/CLMNTGQ/Physical-JEPA/commit/806d2f34a77c218409c440fe1d69c1f34d126111)

The first column opens the exact text before consolidation, including its original status, conditions and evidence. The last column points to the current rule, experiment, archive or proposal. Retired numbers remain reserved.

**Numbering correction.** The 28 December material-state record retains its original ADR-0020 identity in this history. Its evidence rule now lives in AIDR-0006. The 29 December guide record also used 0020 and now has the unique ID ADR-0023. Both original filenames remain accessible below.

## ADR history

| Original | Subject | Treatment | Current location |
| --- | --- | --- | --- |
| [ADR-0001](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0001-record-architecture-decisions.md) | Record architecture decisions | Moved | [Contribution guide](../CONTRIBUTING.md) |
| [ADR-0002](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0002-separate-the-simulator-from-learned-inference.md) | Separate the simulator from learned inference | Kept | [ADR-0002](../ADR/0002-separate-the-simulator-from-learned-inference.md) |
| [ADR-0003](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0003-run-the-first-mechanics-studies-on-reduced-systems.md) | Run the first mechanics studies on reduced systems | Archived | [Historical scope](decision-history.md#initial-reduced-systems) |
| [ADR-0004](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0004-represent-observations-as-a-graph-of-load-and-scene-pairs.md) | Represent observations as a graph of load and scene pairs | Kept | [ADR-0004](../ADR/0004-represent-observations-as-a-graph-of-load-and-scene-pairs.md) |
| [ADR-0005](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md) | Use MicroDuck in MuJoCo for the active empirical suite | Kept | [ADR-0005](../ADR/0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md) |
| [ADR-0006](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0006-pin-policy-and-actuator-dependencies-outside-git.md) | Pin policy and actuator dependencies outside Git | Merged | [ADR-0005](../ADR/0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md) |
| [ADR-0007](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0007-control-payload-and-ground-response-at-a-seam.md) | Control payload and ground response at a seam | Moved | [Experiment note](../research/JOURNAL.md#load-and-surface-seam) |
| [ADR-0008](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0008-restore-the-full-state-before-paired-branches.md) | Restore the full state before paired branches | Kept | [ADR-0008](../ADR/0008-restore-the-full-state-before-paired-branches.md) |
| [ADR-0009](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0009-count-physical-contacts-and-preserve-full-trajectories.md) | Count physical contacts and preserve full trajectories | Merged | [ADR-0011](../ADR/0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) |
| [ADR-0010](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0010-separate-explanatory-renders-from-model-inputs.md) | Separate explanatory renders from model inputs | Merged | [ADR-0002](../ADR/0002-separate-the-simulator-from-learned-inference.md) |
| [ADR-0011](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) | Keep a frozen scoring path beside full regeneration | Kept | [ADR-0011](../ADR/0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) |
| [ADR-0012](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0012-keep-prediction-and-paid-measurement-as-separate-studies.md) | Keep prediction and paid measurement as separate studies | Kept | [ADR-0012](../ADR/0012-keep-prediction-and-paid-measurement-as-separate-studies.md) |
| [ADR-0013](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0013-use-one-layout-for-the-two-companion-papers.md) | Use one layout for the two companion papers | Moved | [Series layout](../paper/README.md) |
| [ADR-0014](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0014-exchange-frozen-forecasts-through-an-explicit-interface.md) | Exchange frozen forecasts through an explicit interface | Proposed | [Shared interface proposal](../research/forecast-interface.md) |
| [ADR-0015](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0015-separate-forecast-generation-from-projection-scoring.md) | Separate forecast generation from projection scoring | Merged | [ADR-0002](../ADR/0002-separate-the-simulator-from-learned-inference.md) |
| [ADR-0016](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0016-share-mujoco-outcomes-without-a-runtime-dependency.md) | Share MuJoCo outcomes without a runtime dependency | Kept | [ADR-0016](../ADR/0016-share-mujoco-outcomes-without-a-runtime-dependency.md) |
| [ADR-0017](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0017-separate-candidate-prediction-from-response-fitting.md) | Separate candidate prediction from response fitting | Merged | [ADR-0018](../ADR/0018-isolate-source-inputs-and-audit-exposure.md) |
| [ADR-0018](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0018-isolate-source-inputs-and-audit-exposure.md) | Isolate source inputs and audit exposure before a crossing pilot | Kept | [ADR-0018](../ADR/0018-isolate-source-inputs-and-audit-exposure.md) |
| [ADR-0019](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0019-project-crossing-factors.md) | Resolve physical factors from simulator branches | Merged | [ADR-0018](../ADR/0018-isolate-source-inputs-and-audit-exposure.md) |
| [ADR-0020 · guided systems](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0020-separate-controlled-guides.md) | Separate controlled guide experiments from robot qualification | Renumbered | [ADR-0023](../ADR/0023-separate-controlled-guides.md) |
| [ADR-0020 · material state](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0020-separate-material-and-state-evidence.md) | Separate material response from the state of a particular support | Merged | [AIDR-0006](../AIDR/0006-bound-what-identical-histories-can-reveal.md) |
| [ADR-0021](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0021-freeze-guide-forecasts.md) | Separate forecast generation from matched mechanical tests | Merged | [ADR-0011](../ADR/0011-keep-a-frozen-scoring-path-beside-full-regeneration.md) |
| [ADR-0022](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0022-separate-law-detection-from-response.md) | Separate detection of a physical law from estimation of its effect | Merged | [AIDR-0006](../AIDR/0006-bound-what-identical-histories-can-reveal.md) |

## AIDR history

| Original | Subject | Treatment | Current location |
| --- | --- | --- | --- |
| [AIDR-0001](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0001-make-unseen-physical-combinations-the-primary-question.md) | Make unseen physical combinations the primary question | Kept | [AIDR-0001](../AIDR/0001-make-unseen-physical-combinations-the-primary-question.md) |
| [AIDR-0002](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0002-test-scalar-memory-against-direct-decision-learning.md) | Test scalar memory against direct decision learning | Moved | [Experiment note](../research/JOURNAL.md#scalar-memory) |
| [AIDR-0003](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0003-disentangle-predictor-accuracy-from-decoder-compatibility.md) | Disentangle predictor accuracy from decoder compatibility | Kept | [AIDR-0003](../AIDR/0003-disentangle-predictor-accuracy-from-decoder-compatibility.md) |
| [AIDR-0004](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0004-test-compositional-memory-beyond-training-path-length.md) | Test compositional memory beyond training path length | Moved | [Experiment note](../research/JOURNAL.md#path-length) |
| [AIDR-0005](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0005-distinguish-repeated-from-independent-evidence.md) | Distinguish repeated from independent evidence | Merged | [ADR-0004](../ADR/0004-represent-observations-as-a-graph-of-load-and-scene-pairs.md) |
| [AIDR-0006](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0006-bound-what-identical-histories-can-reveal.md) | Bound what identical histories can reveal | Kept | [AIDR-0006](../AIDR/0006-bound-what-identical-histories-can-reveal.md) |
| [AIDR-0007](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0007-break-the-association-between-past-and-future-materials.md) | Break the association between past and future materials | Moved | [Experiment note](../research/JOURNAL.md#material-replacement) |
| [AIDR-0008](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0008-reallocate-commands-at-a-fixed-evidence-budget.md) | Reallocate commands at a fixed evidence budget | Moved | [Experiment note](../research/JOURNAL.md#command-allocation) |
| [AIDR-0009](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0009-isolate-the-contribution-of-sensor-dependent-path-weights.md) | Isolate the contribution of sensor-dependent path weights | Moved | [Experiment note](../research/JOURNAL.md#sensor-dependent-path-weights) |
| [AIDR-0010](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0010-fit-a-fixed-shared-target-space-on-training-trajectories.md) | Fit a fixed shared target space on training trajectories | Archived | [Historical scope](decision-history.md#fixed-pca-target) |
| [AIDR-0011](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0011-model-action-forecasts-jointly.md) | Model action forecasts jointly | Archived | [Historical scope](decision-history.md#joint-gaussian-forecasts) |
| [AIDR-0012](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0012-split-paired-families-and-retain-all-fits.md) | Split paired families and retain all fits | Kept | [AIDR-0012](../AIDR/0012-split-paired-families-and-retain-all-fits.md) |
| [AIDR-0013](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0013-keep-the-failed-primary-energy-comparison.md) | Keep the failed primary energy comparison | Kept | [AIDR-0013](../AIDR/0013-keep-the-failed-primary-energy-comparison.md) |
| [AIDR-0014](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0014-calibrate-forward-intervals-and-audit-risk-separately.md) | Calibrate forward intervals and audit risk separately | Moved | [Experiment note](../research/JOURNAL.md#coverage-and-risk) |
| [AIDR-0015](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0015-report-the-signed-material-intervention-alongside-ordinary-walking.md) | Report the signed material intervention alongside ordinary walking | Kept | [AIDR-0015](../AIDR/0015-report-the-signed-material-intervention-alongside-ordinary-walking.md) |
| [AIDR-0016](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0016-bound-the-value-of-revealing-only-the-tile.md) | Bound the value of revealing only the tile | Moved | [Experiment note](../research/JOURNAL.md#privileged-tile-identity) |
| [AIDR-0017](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0017-locate-attenuation-before-changing-the-predictor.md) | Locate attenuation before changing the predictor | Merged | [AIDR-0003](../AIDR/0003-disentangle-predictor-accuracy-from-decoder-compatibility.md) |
| [AIDR-0018](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0018-keep-projected-ridge-as-a-control-for-the-target.md) | Keep projected ridge as a control for the target | Merged | [AIDR-0003](../AIDR/0003-disentangle-predictor-accuracy-from-decoder-compatibility.md) |
| [AIDR-0019](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0019-evaluate-a-learned-ema-target-on-paired-futures.md) | Evaluate a learned EMA target on paired futures | Kept | [AIDR-0019](../AIDR/0019-evaluate-a-learned-ema-target-on-paired-futures.md) |
| [AIDR-0020](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0020-audit-the-frozen-sensor-target.md) | Audit the frozen sensor target | Moved | [Experiment note](../research/JOURNAL.md#frozen-target-audit) |
| [AIDR-0021](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0021-test-repeatable-latent-corrections.md) | Test repeatable latent corrections | Moved | [Experiment note](../research/JOURNAL.md#low-rank-correction) |
| [AIDR-0022](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0022-test-observations-after-a-switch.md) | Test observations after a switch | Archived | [Historical scope](decision-history.md#stopped-low-rank-correction) |
| [AIDR-0023](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0023-check-load-interactions-before-training.md) | Check load interactions before training | Merged | [AIDR-0015](../AIDR/0015-report-the-signed-material-intervention-alongside-ordinary-walking.md) |
| [AIDR-0024](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0024-test-centred-interaction-alignment.md) | Test whether a latent interaction survives a new launch | Proposed | [Alignment proposal](../research/centred-alignment-proposal.md) |
| [AIDR-0025](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0025-require-action-transfer-controls.md) | Distinguish reading the load from forecasting a different movement | Merged | [AIDR-0001](../AIDR/0001-make-unseen-physical-combinations-the-primary-question.md) |
| [AIDR-0026](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0026-isolate-physical-action-response.md) | Isolate the predictor contribution to the physical action response | Merged | [AIDR-0003](../AIDR/0003-disentangle-predictor-accuracy-from-decoder-compatibility.md) |
| [AIDR-0027](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0027-test-physical-differences.md) | Test predictive embeddings of physical differences under controlled transfer | Kept | [AIDR-0027](../AIDR/0027-test-physical-differences.md) |
| [AIDR-0028](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0028-compare-signed-and-frozen-targets.md) | Compare a learned target with fixed coordinates and direct effect prediction | Kept | [AIDR-0028](../AIDR/0028-compare-signed-and-frozen-targets.md) |
| [AIDR-0029](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0029-score-threshold-response-by-command.md) | Score threshold response by command | Moved | [Experiment note](../research/JOURNAL.md#threshold-response-by-command) |

## Initial reduced systems

The robot suite superseded the initial analytical and guided tasks as the walking reference. The earlier mechanics remain valid within their original domains. The later independently checked guides have their own scope.

Original · [ADR-0003](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/ADR/0003-run-the-first-mechanics-studies-on-reduced-systems.md) · Related decision · [ADR-0005](../ADR/0005-use-microduck-in-mujoco-for-the-active-empirical-suite.md)

## Fixed PCA target

The original benchmark used a shared whitened 16-component basis trained on future trajectories. This is the historical target for the energy comparison. The sensor JEPA uses a learned target.

Original · [AIDR-0010](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0010-fit-a-fixed-shared-target-space-on-training-trajectories.md) · Related decision · [AIDR-0019](../AIDR/0019-evaluate-a-learned-ema-target-on-paired-futures.md)

## Joint Gaussian forecasts

A shared four-dimensional Gaussian draw coupled eight actions under the historical energy objective. Keep its covariance restrictions and comparison separate from newer deterministic point estimates.

Original · [AIDR-0011](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0011-model-action-forecasts-jointly.md) · Related decision · [AIDR-0013](../AIDR/0013-keep-the-failed-primary-energy-comparison.md)

## Stopped low-rank correction

The 60 + 20 switch replay missed the zero sensor comparison and the ordinary XY safeguard. Preserve this negative decision. It supplies no evidence for the 50 + 70 correction clock.

Original · [AIDR-0022](https://github.com/CLMNTGQ/Physical-JEPA/blob/806d2f34a77c218409c440fe1d69c1f34d126111/AIDR/0022-test-observations-after-a-switch.md) · Related decision · [AIDR-0028](../AIDR/0028-compare-signed-and-frozen-targets.md)
