# Can we identify a writer from interactions alone?

1 January 2027 · Retrospective mathematical diagnostic on the [completed study](audit.json). The additional comparison cannot rescue the original neural claim. No new examples, training, scoring metric or changes to the earlier protocols.

## Question

A collision forces one or more measured double changes to vanish, giving a necessary check. Whole-vector agreement within each cell is sufficient for preserving interactions but also requires preserving main effects. Do the data admit two distinct deletions that preserve **every** clean interaction exactly, for possibly different clean tables consistent with the very same measurements?

## Test

For each of the 16 candidates on all 24 initial changed panels and all 24 follow-up panels use only the two calibration views, the measured channels and the stated gain and error bound. Treat nuisance vectors as arbitrary per pair and knot. Allow arbitrary main effects per object and command. Do not impose the data generator's parametric form, tie values across commands or use the true mask in fitting. The fitted interaction must be a function of the codes and command. On a complete grid this requires the clean table to be a code-pair table plus separate row and column effects. Minimize the maximum Euclidean residual to this subspace across pairs and knots.

Bound that distance on both sides. A feasible table gives an upper bound. Any contrast annihilating the subspace gives a lower bound via its inner product with the observations divided by the sum of its vector norms. Use alternating projections to search for witnesses. Report a candidate as feasible only with an upper bound below the calibrated radius, infeasible only with a lower bound above it, and unresolved otherwise. Leave numerical slack of at least $10^{-8}$ and cap the search at 4096 updates per candidate. Report the actual margins. Cross-check every nesting against the original necessary and sufficient tests. Check a small example with a known answer and invariance to adding object offsets.

## Decision

Count unique correct, ambiguous, empty, wrong and unresolved panels, and list the numbers of feasible candidates. A single additional feasible deletion refutes uniqueness within this larger model class. A proof of uniqueness here still concerns only these calibration data and this writer family. Keep the stipulated nuisance model separate from known-template identification. Retain the original results even if every case is unresolved.
