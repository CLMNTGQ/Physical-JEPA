# Independent review of Physical-JEPA

This is a review form for the [decoder study](../paper/decoder-transfer.tex). No external reviewer has completed it. A same-machine rerun or second implementation of a metric checks reproducibility of the computation. It cannot supply an independent scientific assessment.

## Reproduction on a fresh machine

1. Record the commit SHA, OS, CPU, Python, BLAS and PyTorch versions, available memory and wall time. Use a fresh checkout and the [pinned environment](../requirements.txt). Work on a copy because full runs replace CSV files.
2. Follow [the build steps](../README.md#run-the-study). Recreate the six figures. Inspect Table 2 against the mean over the two peak-goal horizons for each seed. Count physical families independently of paths and durations.
3. For the quickest check, use [the frozen replay](../experiments/replay_transfer.sh). It verifies the 168 model files, creates a temporary checkout of the experiment code and compares 18 tables against their archived counterparts. The scalar archive and separate direct bound require the full width script. An alternative machine may differ numerically. Record the first mismatch and whether the decision criterion changes.
4. For a full replication, run all three reproduction scripts from the README in order without preexisting checkpoints. Compare every output including the [test score hashes](../results/v2/transfer_test_hashes.csv). Report any differences before altering tolerances or software.
5. Check the [independent arithmetic](../experiments/check_transfer.py) and [decision-level audit](../experiments/decision_audit.py). Independently recompute the primary intervals using a separate implementation. Report training data reuse, pilot seed reuse, external dependencies and evidence of leakage if present.
6. Assess [the earlier width criterion](decoder-protocol.md) and [the transfer criterion](transfer-lock.md) separately. Preserve the negative results. Photographic inputs, real robot observations and an official LeWorldModel checkpoint are absent.

## Questions that could overturn the interpretation

- Can independent verification recover the raw ranking for all four candidates, including the early time steps that determine peak cost?
- Could the transfer finding follow from a change of input scaling alone? Could a fixed output transformation suffice across systems? The full refit changes several components together.
- Do labels and computation favor one baseline? The trace control approximates the microstep peak using eight samples. The sensor and image systems observe different information.
- Does the closest work already cross predictor and decoder versions with a frozen encoder and the same cost labels? Compare the [literature and current scope](transfer-results.md#position-in-the-literature).
- Does the effect remain practically useful on a published model with a different sensor process and candidate distribution? Available evidence cannot answer this.
- Are the locked gains attainable for the development-selected controls? The practical margins exceed those controls' observed peak-goal regrets. The initial system contrasts give a separate assessment.

## Rating sheet

For each item supply a score from 1 to 5, one supporting observation with a figure, code path or reference, one counterargument and the single change that would matter most. Use 1 for a fundamental defect, 3 for substantial unresolved issues and 5 for compelling evidence. The internal goal is at least 4 **on every criterion**. Record any veto separately from the numerical ratings.

| Criterion | What to check | Rating and reasons |
| --- | --- | --- |
| Scientific question | Precise first-choice intervention, decision relevance, falsifiability | Pending |
| Novelty | Difference from plan ranking, oracle substitution, calibration and compatibility studies | Pending |
| Rigor | Target freeze, matched labels, protocol history, statistical unit and uncertainty | Pending |
| Empirical strength | Strong baselines, effect sizes, robust mechanisms, realistic transfer | Pending |
| Clarity | Does a reader distinguish decoder recovery, original system gain and improvement over competitors? | Pending |
| Reproducibility | Fresh run, documented differences and independent scoring | Pending |

Record reviewer independence, commit SHA, conclusion, strongest objection and whether the evidence supports an archival submission. The review should remain independent of the internal target.
