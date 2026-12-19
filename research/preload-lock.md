# P1c and P1d · Preload, engagement and observable actions

19 December 2026 · [Standing direction](direction-a.md) · [Prior result](contact-results.md). Prospective development protocol before simulating the new law. This is a second-law pilot. No P2 architecture search and no confirmation on these families.

**Question.** Can a predictive memory tell which actions on an untried pair are constrained by earlier movements? In P1b we specified how often a response transfers. Here all outcomes follow from continuous physical settings. The strongest competing explanation is that a rule counting engagements or a simple mechanical inversion is sufficient. Distinguish the effect of the information from the quality of a learned representation.

## 1. Two springs and an independently adjusted preload

Use an overdamped Kelvin–Voigt element with primary stiffness $k=100$ N/m, damping $c=35$ Ns/m and a second compression spring of stiffness $3k$ engaging at displacement $d_j$. Body $i$ applies a constant preload $P_i$. Write $T_j=k d_j$. Draw four independent $P_i$ uniformly from [1,3] N and four independent $T_j$ uniformly from [4,6] N. Each record starts at its own loaded equilibrium, before secondary contact. Sensors measure **changes** in position, with no absolute equilibrium reading. Neither a transfer variable nor a reliability label is sampled.

For a positive force step $u$ held for one second, write $z=k(x-P_i/k)$ in force-equivalent units, $g_{ij}=T_j-P_i$ and $\tau=c/k$. The exact dynamics are

$$
 \tau \dot z+z+3(z-g_{ij})_+=u,\qquad z(0)=0.
$$

Before contact $z=u(1-\exp(-t/\tau))$. If the free response reaches $g$ at $t_*$, use $z=g+(u-g)(1-\exp(-4(t-t_*)/\tau))/4$ from then on. Sample 16 equally spaced times including the final time and excluding reset. Add independent Gaussian noise of .08 N in $z$ (0.8 mm) to historical measurements. Report position MSE in mm². The target is noise-free and held by the evaluator. This is a scalar, inertia-free loading model. Neither lifting dynamics nor a hardware model is intended.

## 2. Matched intervention

Body 0 on support 0 has never been tried. Give three disjoint three-edge paths from that body to that support, through intermediate support $r$ and body $r$, for $r=1,2,3$. The paths use $(0,r),(r,r),(r,0)$. Randomize local names and path order. Each record has two steps with separate resets, a common .55 N step followed by the indicated step. Let L, M and H denote .8, 3.15 and 6.2 N. Call the three paths A, B and C. The outer commands are (H,H), (H,L), (L,H) respectively. Only the middle commands vary.

| History | A middle | B middle | C middle |
| --- | --- | --- | --- |
| Weak | L | H | M |
| Intermediate | M | H | L |
| Strong | H | L | M |
| Placebo | L | M | H |

All arms match 18 commands, local names, resets, noise by slot, underlying settings, targets and goals. In the weak and strong arms the number of engaged records is identical in each family. Placing H on A should complete a path of engaged pairs. The placebo moves the stronger measurements between incomplete routes. Do not equate equal activation counts with identical information from inequalities.

Eight query steps are .85, 1.35, 1.95, 2.55, 3.15, 3.9, 4.9 and 6.2 N. Evaluate each raw response and a shared two-dimensional frozen predictive embedding. Use the same independently drawn target displacement in [14,40] mm for a secondary first-action choice, minimizing expected squared terminal error. Models cannot observe the goal before forecasting. They get the commands, relative traces, time grid and path structure only. No target-pair experience, adaptation, physical settings, engagement indicators or alternative futures at inference.

## 3. Structural and statistical tests

- **P1c.** Compute the exact feasible interval of the missing gap from noiseless observations. An engaged record identifies a gap and an inactive one imposes a lower bound. Include physical box constraints. Check extrema against independent linear programs and forward-simulate extremal witnesses. Compare per-action ambiguity and the number of active records. Check the step solution against numerical integration.
- **Noisy controls.** Use a training-prior forecast, a single-path physical inversion and posterior integration over all latent settings under the simulator law. Use midpoint quadrature at 48 nodes per physical setting, repeat at 96 to assess resolution. Forecast distributions jointly across actions. Compare with the prior disagreement JEPA adapted to three routes and explicit commands, a raw trajectory variant, and an unconstrained path-pooling trajectory network. Give all models the same traces. The Bayesian calculation knows the physical law, noise and generating prior. It estimates the best attainable population performance under these assumptions. The strong physical control is part of the test.
- **Population shift witness.** Separate from the independent main families, test a paired adjustment with settings centred at $P=2,T=5$ N. A continuous common shim $s$ in [−.7,.7] N adjusts body 3 by $s$ and $(P_0,T_1,T_2,P_2)$ together by $b s$, where $b$ is a fixed orientation +1 or −1 for the population. Compare both orientations at matched $s$ and symmetric shim values. The weak histories should be identical, with different targets and the same marginal target distribution. Check that the strong history breaks the collision. This constructed stress deliberately ties adjustments together. It is not a claim about a naturally occurring frequency. No orientation enters the independent main study.
- **P1d.** Derive when the set of clean histories identifies an action-conditioned future, bounds for arbitrary point predictors and limits of calibrated transfer. Examine the onset of a single bridge at the final sampling time. The derivative of the trajectory with respect to the gap should vanish there. Test whether a small engagement depth produces quadratic history separation, leading to a fourth-root gap scale with repeated noisy measurements. Separate one-sided local results from the fully inactive case. Compare against previous work before any originality claim.

## 4. Fixed development checks and resources

- Seeds 812100 for the independent 4,096-family reference readout, 812110–812112 for three independent 4,096-family training sets, 812230 for 1,024 new evaluation families and 812240 for 512 mirrored pairs in the stress calculation. Sample one of the four layouts per training family. Evaluate all four for each development family. Refit the existing comparators, one initialization per training population, 1,500 AdamW updates each, 64 examples per batch, four draws during training and 32 at evaluation. Report all fits. A fit under the new law is not a zero-shot weight transfer.
- **Primary comparison.** Require identical weak/strong engagement counts in every family and positive clean high-command ambiguity in the weak arm that resolves in the strong arm. Low-command futures must remain invariant. Require at least 10% relative reduction in mean raw forecast MSE for strong versus weak with the posterior control and a positive lower descriptive 95% limit on the paired absolute gain. Require no comparable gain from the placebo (less than half the strong gain). The intermediate layout must contain both resolved and unresolved high-command cases. A pure count rule cannot distinguish the weak and strong arms. Compare the simple physical predictor directly.
- Report means, paired intervals over families conditional on fits, calibration at the maximum query, projected errors, joint energy score on frozen action contrasts and first-action regret. Check whether each learned control follows the intervention and compare absolute performance. Use the posterior refinement to flag unstable results if relative raw risk changes by over 2%. No post hoc architecture tuning or reuse of development families in confirmation.
- **Decision.** If the physical checks fail, close this construction or qualify the conclusion. If they pass, assess a paper about action-specific information and calibration on at least two laws. Reopen a method paper only with evidence for a mechanism that beats simpler controls given the same records, on fresh families and without worse uncertainty estimates. A strong effect from moving a command alone does not establish a learned benefit.
