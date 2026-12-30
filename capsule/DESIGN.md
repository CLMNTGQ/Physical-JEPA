# How many bits preserve the effect of a support change?

30 December 2026 · Capsule-JEPA feasibility study · [Starting revision](https://github.com/CLMNTGQ/Physical-JEPA/commit/2e11f89ddae1895ce6a4f0c7f8d609ff3b941cf5)

This protocol precedes the capsule results. Full-precision scores on these guides are already known. The [replication](../research/mode-transfer.md) failed its main comparison. The present study asks whether a frozen predictor can reuse a short message about one component with another partner. It cannot change that earlier decision.

## Seal before the query

Use the [existing controlled design](../mode_test/DESIGN.md), including the same 1,152 training families and both exposed blocks of 192 high-mass, high-stiffness families. Keep the two original panels, mixed single mass and nominal mobile link with the threshold spring on. They share families. Recreate every scheduled fit (1801–1806) by the existing script. Check the original forecasts against the archived hashes before scoring. No new architecture, new training draw, tuning, robot, policy, probe or confirmation.

Each object supplies only two reference traces, 25 noisy displacement samples per trace at 0.15 and 0.50 m/s. Encode the body on the standard support, and each support under a standard body, separately. A common codec serves both supports. The future partner, its readings, the test command, the alternative support, true parameters, roles of other records, case labels, row indices and outcomes cannot enter an object's encoder. The role and codec are fixed by the interface. Read the same codes at 0.24, 0.42 and 0.60 m/s. No target-pair experience. The three commands are known in training, the specific query is deferred.

Allocate B = 4, 8, 16, 32, 64 or 128 bits **per object**. A forecast uses 2B and a signed comparison reuses the body for 3B. Record actual packed symbols. Four-bit records occupy a nibble, with zero padding if individually byte aligned. Charge all instance-specific scales and indices to the message. Keep the shared codec, model and physical priors separate from this payload. Compare to the same frozen predictor without quantization. This is a fixed-rate study, with no entropy coding.

## Fixed comparisons

Candidate: the [difference-loss JEPA](../fixtures/models.py) with its EMA target and frozen physical reader. Compare ordinary JEPA, fixed teacher, both direct trajectory networks, signed-only network, Gaussian kernel, signed kernel and linear ridge. Use all neural fits. Also pass compressed sensor traces through the same candidate to check whether encoding before quantization helps. Do not select a seed or refit a predictor on decompressed data.

For each method fit two principal component bases on training sources alone, one for the body, one pooling the supports. Use the two concatenated context embeddings for neural models and the two traces for non-neural models and the sensor control. Standardize each retained score by its training standard deviation. Quantize asinh of the standardized score uniformly on [−3, 3], using bin centers. Missing coordinates decode to the training mean. At each bit choose the coordinate with largest priority times 4 to the power minus its current allocation, up to 16 bits per coordinate.

- Variance allocation uses the training variance of the coordinate.
- Response allocation multiplies it by the mean squared directional derivative of the model's predicted signed effect at 200 ms along that coordinate. Average over training families and the three commands. The body derivative includes both supports. The support codec pools the two separate derivatives. Use gradients only to design the shared allocation. The fixed encoder never sees a partner at deployment.

Structural comparison: use the four known [equations and parameter ranges](../fixtures/ident_inverse.py) including the mobile law absent from training. Independently estimate the body mass and each support's law, stiffness and relaxation from local reference residuals. Store the law in two support bits. Split the remaining bits evenly between stiffness and relaxation. Send mass in the body slot. Cap each scalar at 24 bits and zero unused bits. No true labels. Report this privileged equation catalogue separately. Include zero signed effect and zero change after replacing the body.

## Predictions and tests

Serialize forecasts before opening the evaluator. In addition to using the original partner, cyclically rotate the **sealed body** by three rows in each 192-family block, leaving support codes fixed. This preserves the mixed law. Recompute target physics using that donor's mass. No new family or reset information reaches a model. Score the change between assignments against always predicting zero change. Dependence through donors precludes treating these rotations as independent observations. Check both assignments against halving the 2 ms integration step. Stop if the signed endpoint drift reaches 0.01 mm.

Primary quantity D = x(A) − x(B) at 200 ms, measured in mm. Average squared errors across commands and fits before families. Report both blocks and pooled RMSE. Separately report command-centered error, common error, signed trajectory RMSE through 500 ms when trained, and RMSE of the change in D after reassignment. Report individual fits and paired contrasts on original D only, using 5,000 within-block family bootstrap draws after averaging fits. Pointwise intervals describe these families conditional on the fitted models.

Preselect **16 bits** per object for the allocation comparison. The conjecture is that response allocation reduces D RMSE relative to variance allocation in both panels and blocks. For the rate sweep, call a budget stable if it and every larger tested budget give at most 5% more RMSE than that method at full precision in all four panel-block cells. This is a proposed engineering tolerance. Also report the direct discrepancy between compressed and original forecasts. Retaining a poor predictor is insufficient.

For a positive JEPA lead require at least 5% lower RMSE than each data-only alternative at 16 bits on both panels, agreement across blocks, positive paired lower bounds and lower reassignment error than zero change on both panels in each block. Keep the raw-input control and both allocations visible. A failed gate stops the broad claim. No automatic training or confirmation follows.

## A necessary bit count

Separately test a stricter, uniform requirement. For supports from each exposed law, hold the new partner fixed at 1.30 kg. Query each support at the three speeds, against a common reference. Greedily pack 200 ms three-vectors, starting with the first support and repeatedly adding the farthest in minimum maximum-coordinate distance. Require pairwise separation above twice ε for ε = 0.1, 0.5 and 1 mm, with a 0.01 mm per-response refinement allowance. Check the allocation-independent witnesses at 1 ms too. With K such supports, a deterministic decoder meeting the tolerance everywhere needs at least ceil(log2 K) support bits, even with exact observations. Publish witnesses. The greedy set is a lower bound for these finite queries. It gives neither an achievable minimum nor a bound on mean error.
