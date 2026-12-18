# P0 · Which action consequences are identifiable?

18 December 2026 · [Direction A](direction-a.md) · [Previous evidence](evidence-results.md) · [Existing physical law](../experiments/composition/worlds.py)

This document fixes the construction and pilot decision before the new simulation. No model is fitted. The claim is about the information available to **any** action-conditioned predictor with the specified observations. It does not claim that a JEPA has learned the result.

## 1. The input seen before the first action

Write $A_{ij}=E_j B_i$ with the invertible surface and body matrices of the planar simulator. Zero position and velocity at every reset. Under command $u$ the applied force is a known time envelope times $G_{ij}u$. Sensor readings are the two positions at eight 0.1 s intervals. Each support response uses a constant envelope. The queried future has the original positive pulsed envelope. The first integration step remains positive, and a constant nonzero drive from rest produces positions collinear with the drive.

The missing response is $(0,0)$. A record contains the responses to two commands on an observed pair. Use these paths, with no numerical identifiers persistent across families.

| Path | Pairs in traversal order | First record in redundant memory | First record in informative memory |
| --- | --- | --- | --- |
| A | $(0,1),(1,1),(1,0)$ | $e_1,e_2$ | $e_1,e_2$ |
| B | $(0,1),(2,1),(2,0)$ | $e_1,e_2$ | $e_1,-e_1$ |
| C | $(0,2),(3,2),(3,0)$ | $e_1,-e_1$ | $e_1,e_2$ |

All middle and terminal records use $e_1,e_2$. Randomize which repeated record gives up its second command. The placebo exchanges a positive first axial command of a repeated record and the negative axial command of C. It creates no lateral measurement on C. Resimulate the commands. Match the multiset of 18 commands, timing, paths, noise by slot, initial state, goals and query futures across layouts. Give the predictor only the tagged sensor records, command schedule, time grid, initial state and menu. Reveal the independent goal only after prediction. Neither the other twin nor a target transition is available.

## 2. A collision of the full input

Use $a=0.22$ and an equally likely sign $s\in\{-1,+1\}$. Define $D(t)=\mathrm{diag}(1,\exp(t))$. Specify the three effective log gains $(b_1,b_2,b_0)$ of body zero by $G_{0j}=A_{0j}D(b_j)$, where the subscript indexes the environment. Other bodies are unchanged.

| Setting | Shared $b_1$ | Separate $b_2$ | Query $b_0$ |
| --- | ---: | ---: | ---: |
| Shared compensation of fraction $c$ | $(1-c)sa$ | $sa$ | $sa$ |
| Separate reference compensated | $sa$ | $0$ | $sa$ |
| Target only | $0$ | $0$ | $sa$ |
| Unknown reliable reference | $-ra$ | $ra$ | $sa$ |

Here $r$ is a balanced sign fixed within a family, independent of the twin sign. The last row has exactly one biased observed pair per world. In the world $s=r$, C is clean and the shared pair has a factor $\exp(-2ra)$. In the world $s=-r$, the shared pair is clean and C has a factor $\exp(2ra)$. The predictor sees identical measurements under the two explanations, even after both surfaces have been measured laterally. The two observed route predictions can disagree without identifying which one to trust.

**Proof of indistinguishability.** At $c=1$, the shared gain cancels. The separate record uses only $\pm e_1$ in the redundant and placebo layouts, and $D(t)e_1=e_1$. All other observed force sequences are unchanged. Induction on the integrator gives identical position histories. Every static input is matched. Coupling additive noise by measurement slot gives identical noisy inputs too. Randomizing the sign thus leaves the entire input distribution unchanged. In the last two rows the same proof applies to every layout, including the informative one.

The target drive gap for any action is

$$
G_{00}^{(+)}u-G_{00}^{(-)}u=2\sinh(a)\,u_2 A_{00} e_2.
$$

It vanishes for axial commands and is nonzero for every command with a lateral component. Different force vectors yield different position traces here because direction is preserved and the radial map is strictly increasing on the force range. For speed $v$ along the drive the integration map has derivative $1-\Delta t(0.75+0.8v)>0$ with $\Delta t=0.01$ and $0\le v\le 5$ on this experiment's envelope. This follows by induction from rest since the maximum drive is below $1.35\exp(1.05)$ and the upper speed boundary is mapped inside the interval. Positivity of the forcing then implies strict monotonicity. Check any projected difference numerically, since the argument concerns the raw positions.

**When a route is known clean.** A constant command gives a recoverable force vector by monotone inversion in the noiseless case. A pair of independent commands identifies both columns. On C the middle and terminal columns therefore yield

$$
G_{30}G_{32}^{-1}G_{02}e_2=E_0 B_3(E_2 B_3)^{-1} E_2 B_0D(sa)e_2=G_{00}e_2.
$$

The informative layout supplies the missing vector on the left. If C is biased the first equality with the clean response is invalid. All statements about recovery are conditional on the specified class of worlds.

## 3. Sharp lower bounds

Let $y_\pm$ be two possible futures represented by $k$ fixed coordinates, with squared loss averaged over coordinates. Grant the estimator the two alternatives and their probabilities. At an input collision, every estimator $f$ satisfies

$$
\tfrac12\sum_{s=\pm1}\|f-y_s\|^2/k
=\|f-(y_++y_-)/2\|^2/k+\|y_+-y_-\|^2/(4k).
$$

The midpoint attains the floor. Apply this independently to raw traces and the frozen embedding. With physical trajectory costs $C_s(j)$, simultaneous choice among the original eight commands has minimum expected excess cost

$$
R_{\mathrm{choice}}=\min_j \frac{C_+(j)+C_-(j)}2
-\frac{\min_j C_+(j)+\min_j C_-(j)}2.
$$

Randomized choices cannot lower it because expected cost is linear in action probabilities. A change of optimum alone does not quantify the price of an unresolved sign.

**Partial compensation with noise.** Grant an oracle the two noiseless support tensors $h_\pm$, the query alternatives and an independent Gaussian noise scale $\sigma$. With $d=\|h_+-h_-\|/\sigma$, the Bayes sign error is $\Phi(-d/2)$. This follows by projecting onto the difference of the means and thresholding at the midpoint. The log likelihood ratio conditional on the positive sign is $L=d^2/2+dZ$, $Z\sim N(0,1)$. For posterior $p=1/(1+\exp(-L))$ the squared error floor is $\mathbb E[p(1-p)]\|y_+-y_-\|^2/k$ by sign symmetry. This is a lower bound with privileged information. A detectable signal need not identify the unknown physical factors.

## 4. P1 pilot and stopping rule

- Use 1,024 new platform families, seed 618230. Use the existing surface and body generator with a base log gain of the second actuator of body 0 redrawn uniformly in $[-.20,.20]$. Effective absolute log gain is at most .42. Randomize surface roles, body and surface names, route order, the repeated record that changes and the physical orientation. Use both signs per family. Keep the prior eight query actions and the previous independent trajectory goal generator. Add axial and lateral scoring queries only.
- Use clean measurements and white noise at 3.5% of the original reference scale. Reuse the frozen two-feature projection from the previous study, with no fit on these data. Sweep $c=0,.25,.5,.75,.9,.95,.99,1$ and a continuous uniform draw per family. Evaluate both biased-reference controls and the target-only control. Compare a physical inversion preferring C when available, a predictor using only the two shared routes, and equal-weight averaging over available route forecasts. Check whether command coverage alone can indicate the remaining ambiguity. Include a numerical integration check at half step.
- Record paired raw and latent errors, sign sensitivity, and first-plan regret on new goals. Report the two-world floors and the fraction of families with different optimal plans. Use physical families as units, average twin losses first, and label all intervals as descriptive. These are pilot decisions, not confirmatory tests.
- **Operational choice for this pilot.** At full compensation, require a positive reduction of noisy lateral MSE when changing the layout with no corresponding axial change for the same law-aware control. Require no spurious sign information on impossible controls. Compare remaining error with the size of the original ambiguity. If an explicit estimator leaves less than 5% of the lateral collision floor in the informative case, even perfection can recover less than that fraction. Close this case for architecture development if the margin is met in raw and latent space. Otherwise a remaining error alone does not justify training. Demand evidence that it is removable with the same observations. Never count irreducible error as potential learning gain. Evaluate the unknown-reference cases independently.

The 5% yardstick is a proposed practical pilot rule on the scale of the ambiguity. It differs from the relative superiority tests of the previous study. A JEPA comparison, second mechanical law, visual transfer and hardware are outside P0 and P1.
