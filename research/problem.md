# The first decision on an unseen physical pair

[Overview](../README.md) · [Theory](theory.md) · [Method](method.md) · [Evaluation](evaluation.md) · [Prior work](related-work.md)

## 1. What is shared across episodes?

Let $i$ index a persistent body configuration and $j$ an environment. A configuration can be the same robot carrying a different load. An environment can be a surface with a particular mechanical response. A hidden physical state $s_t$ evolves according to

$$
s_{t+1}\sim P_{ij}(\cdot\mid s_t,u_t), \qquad
o_t\sim O_{ij}(\cdot\mid s_t).
$$

Neither transition laws nor physical parameters are given to the learner. A history on an observed edge $(i,j)$ is a collection of episodes $H_{ij}$ containing timestamped observations and commands. The interaction between body and environment can be nonlinear. Friction, for instance, depends on both contacting materials.

The **primary information regime** supplies equality relations between sessions. The learner knows which histories share a configuration or an environment with the query, and which share a reference with one another. These relations are an explicit source of supervision. Local node names are randomly permuted and have no persistent meaning across groups.

A stricter extension would infer correspondences from independent cues. Without such cues two identical-looking surfaces can be indistinguishable before contact. This extension must be evaluated separately.

## 2. Information available at commitment

For a target $(i,j)$, a minimal connected set of support edges is

$$
S=\{(i,k),(\ell,k),(\ell,j)\},\qquad i\ne\ell,\quad j\ne k.
$$

The body and surface histories meet through $(\ell,k)$. The anchor can make relative responses comparable under a suitable structural assumption. More generally the observations form a bipartite graph, with configurations on one side and environments on the other.

| Available to every competing model | Reserved for training on other groups or for scoring |
| --- | --- |
| Source histories, their equality relations, known command semantics and sampling times | Future sensor traces from the query pair |
| One pre-action observation $o_0$ and the same two admissible candidate plans $a,b$ | Realized costs of the query plans |
| A declared goal given at decision time | Simulator parameters, internal state and paired resets for the evaluator only |

In the primary study the plan menu is supplied before the goal and held fixed across the comparisons. The model forms a goal-independent record $m=M(I)$ from the permitted evidence $I$ before receiving the objective. All information available to the decision rule apart from that objective, including any bypass from $o_0$, is part of $m$. Multiple objectives may query a frozen record. No outcome is written back. Model weights, normalization, retrieval indices and calibration are frozen before test.

**First decision** means before any action response from the query pair. A hidden warm-up, a balancing controller that already adapted on the new surface, or a stack of frames after a settling motion would change the problem. A static image or initial posture can itself be informative. We therefore separate matched initial observations from a natural-view condition and measure an initial-observation-only baseline.

## 3. What must transfer?

A plan is a fixed command sequence or a fixed low-level controller run for a common physical duration. The controller may react within the plan. There is no high-level replanning before the scoring horizon. Let $Y^a$ be the resulting trace under intervention $a$, and let $\phi(Y^a)$ be a bounded vector of observable outcomes with predeclared units and scales. The same candidate has the same semantics in all relevant sessions.

For a fixed physical instance $\theta$ including the query start distribution, define

$$
\mu_\theta^a=\mathbb E_\theta[\phi(Y^a)], \qquad
d_\theta=\mu_\theta^a-\mu_\theta^b,\qquad
D_\theta(w)=w^\top d_\theta.
$$

Expectations integrate process and measurement noise under each plan. The unknown physical instance stays fixed. The objective $w$ assigns the cost $J_\theta(a,w)=w^\top\mu_\theta^a$. Lower is better, so $D_\theta(w)<0$ favors $a$. Nonlinear physical objectives can use nonlinear features. For example, squared terminal error to a goal $r$ uses $(x^2,x)$ with weights $(1,-2r)$ after dropping a common constant.

The primary outcome is **first-decision regret**

$$
R_\theta(\hat a,w)=J_\theta(\hat a,w)-
\min_{c\in\{a,b\}}J_\theta(c,w).
$$

Regret is zero for ties. A wrong decision costs the absolute gap. Each method faces exactly the same candidates. This definition measures ranking within a menu, with no claim about finding a globally optimal motion.

We ask whether the preferred plan is determined by the evidence. Multiple sets of physical parameters may yield that same choice. In particular, even if a product $b_i s_j$ is known, rescaling all body factors by a positive constant and dividing all surface factors by it leaves the products unchanged. Interpretable labels on memory slots cannot resolve this ambiguity.

### Does the reference change a plan?

For a fixed menu and goal, compare the optimal expected regret with all histories to the optimal expected regret when the reference alone is hidden. In the [review](review.md#what-changes-when-the-primary-score-is-average-regret) these are $\mathcal B(I)$ and $\mathcal B(I^-)$. Their difference measures decision value before committing to a learning architecture.

Consider two equally likely physical instances whose outer histories are identical. A reference distinguishes them perfectly. If their signed gaps are $d_+>0$ and $d_-<0$, the reference saves exactly $\min(d_+,|d_-|)/2$ in expected regret. With the reference the decision is exact, while without it each fixed plan is wrong in one instance. For worlds L and R of the [slider](theory.md#4-a-slider-with-a-hard-stop), keeping full source motion, this is $1/32$. The deterministic worst-case value for the same two choices without the reference is $1/16$. The distinction follows from the different criteria, with no change in data.

## 4. The simplest competing explanation

Fix the start, plans, horizon and objective across a rectangle. Let $D_{ij}$ denote its expected cost gap. Write

$$
D_{ij}=D_{ik}+D_{\ell j}-D_{\ell k}+\eta_{i\ell jk}.
$$

This identity defines a mixed difference $\eta$. It gives a prediction only after an assumption on that difference. If $|\eta|\le\epsilon$ and each of the three source gaps has absolute estimation error at most $\delta_e$, the additive estimate $\widehat D_{\mathrm{add}}$ obeys

$$
|D_{ij}-\widehat D_{\mathrm{add}}|\le\epsilon+\sum_{e\in S}\delta_e.
$$

The triangle inequality proves the bound. A magnitude strictly larger than the right-hand side identifies the sign. A smaller magnitude can leave the sign unresolved. This bound is conditional on valid error limits, comparable states and source action coverage. It does not yield a bound from raw observations alone.

**Why a world model might matter.** A mechanism can compose cleanly before the sensor clips, the contact changes or a cost is applied, while the resulting cost gaps do not compose. The [hard-stop example](theory.md#4-a-slider-with-a-hard-stop) makes this precise. An explicit system identification method can exploit the same information. It is an essential comparator.

## 5. Where identification fails

With unrestricted $P_{ij}$, hold all source laws and the pre-action observation fixed. Choose two target laws that interchange the outcomes of $a$ and $b$ with a nonzero cost gap. They generate identical evidence and require opposite choices. No amount of additional data on those same sources can rule one out.

A positive result therefore needs a stated restriction on the family of mechanisms or a learned prior whose validity is tested on independent groups. Connectivity alone cannot guarantee transfer. In the other direction, a strong population prior can yield useful predictions even on a disconnected graph. The [theory](theory.md) isolates the assumption that changes each conclusion.
