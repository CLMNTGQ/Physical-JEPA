# Fixed-budget order comparison

This question arose **after** the initial joint fits. The first five seeds were exploratory. Fitting the target with exact predictor means did not restore the useful output at retention 0.85. With a 400-step warm start at 0 versus 1 followed by 800 steps at 0.85, the mean regrets were 0.1125 and 0.3125. Different exposure to the nuisance law could explain this. The post hoc experiments are in [finite.py](../experiments/finite.py) under profile, free and start.

## Before the new runs

Use [order.py](../experiments/order.py) with 32 untouched initializations 7000 through 7031 paired across schedules. Keep the one-dimensional two-tower architecture, full population probabilities and rate 0.004. Compare 200 Adam steps at retention 0 then 200 at 1 with the reverse order. Reset optimizer moments at each boundary, keeping both networks. Finish with 800 identical steps at 0.85. The final objective, total exposure and update counts match. No comparison to an optimized curriculum is intended.

The primary contrast is mean regret for 1 then 0 minus mean regret for 0 then 1 at 1200 total steps and retention 0.85. Use a two-sided paired sign-flip test on seed differences, exact by integer convolution, and a 95% paired percentile bootstrap interval, 20,000 draws and random seed 9817. Report direction even if nonsignificant. Treat only this contrast as primary. The null requires sign symmetry under exchange of order labels. Intervals describe initialization variability conditional on this implementation.

Secondary diagnostics repeat at 0.5 and 0.88. At 0.85 continue both arms for 2,400 more steps with one optimizer reset. Record projection, subspace score deficit and error of the action-conditioned forecast. A transient difference is an optimization observation at this budget. Do not equate it with a universal change in the population cutoff.
