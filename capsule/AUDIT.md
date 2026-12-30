# Follow-up after inspecting the rate curves

30 December 2026 · Exploratory analysis on the same frozen forecasts

At 16 and 32 bits and even at full precision, the candidate misses the zero-change control for a body switch on the mixed panel. Check where this failure occurs before changing the model. For every model, budget and block, compare the predicted change p with the physical change t. Report root mean square amplitudes, the projection coefficient a = ⟨p,t⟩ / ⟨t,t⟩ and the error component orthogonal to the truth. Then

    mean((p − t)²) = (a − 1)² mean(t²) + mean((p − a t)²).

Pool fit, family and command entries with equal weights, without averaging predictions. The decomposition uses outcomes for diagnosis only. A high residual can include structured errors, noise, bias and differences between fits. It does not identify a causal mechanism or propose a fitted correction. Retain the original tests in DESIGN.md.

Separately, illustrate the interface on the first mixed family in the first fit at 32 bits with response allocation. Use its prescribed donor. The example is illustrative and cannot support model selection.

### Localize the full-precision mixed result

After the pooled decomposition, split the original mixed predictions by the three known evaluator laws and three commands. Compare full precision only, using both blocks and pooled scores for every archived method. Report all nine cells. The law label stays in scoring. Require improvement over zero change in both blocks to describe a useful cell. Treat all comparisons as descriptive and leave the primary result unchanged.
