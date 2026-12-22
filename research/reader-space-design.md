# Does the improvement reach the frozen reader?

23 December 2026 · Post hoc diagnostic specified after seeing the [aggregate comparison](../sweep/response/summary.csv). Retain every model and decision from the [original development design](response-design.md).

With the same folds and no tuning, split each 32-dimensional signed latent error into its component along that command's fixed forward reader and the orthogonal residual. For an error e and normalized nonzero reader u, report the mean squared length per coordinate of each component, verified to sum to total latent MSE. The contribution in physical units also weights the parallel error by the squared reader norm and squared physical scale. Compare the repeated-response filter to the unchanged model, the unfiltered fit, variance and additive controls over all seeds and both launches. This can localize an objective mismatch. It cannot establish the cause of the loss or make the trained reader optimal.

Independently reconstruct the filters with a separate solver, regenerate the paired data errors and check that all original reported metrics agree. Include all charges, actions, starts and families. No new variant, score selection or additional fitted parameters.
