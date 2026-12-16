# Can the scientific claim survive a simpler explanation?

[Overview](../README.md) · [Baseline under review](https://github.com/CLMNTGQ/Physical-JEPA/tree/803751411467c721f227af65d64f2634d6a71e66) · [New analysis](reference-information.md) · [Proposed tests](evaluation.md)

Internal critical review, 16 December 2026. This is a mathematical and bibliographic assessment. It carries no external peer endorsement. No learned performance is reported.

## Decision

**Keep the first decision on an unseen physical pair. Narrow the claim before model development.** The current proofs establish when a decision can be recovered. The current algorithm could achieve exactly the same choices as a direct regression network. A submission claiming a general JEPA advantage would be premature.

The sharper question is whether a world model with limited capacity should preserve **the part of an action comparison that becomes predictable only after seeing the shared reference**. A highly predictable signal may indicate which command was issued while saying nothing about which command works better on a new surface.

| Question | Verdict | Consequence |
| --- | --- | --- |
| Are the original results new? | The binary derivation checks out under its assumptions. The missing combination, conditional adaptation and decision sufficiency each have close precedents. Priority of the exact geometric expression is unresolved. | Treat it as a diagnostic and supporting result. |
| Does the architecture add a capability? | The wiring permits reference comparisons but does not force the model to use them. A direct model can implement the same deployed function. | Test the learning signal separately from the wiring. |
| When can a latent target help? | Under a restricted predictive interface a nonlinear observable can preserve decision information erased by another prediction target. Choice of target and available capacity matter. | Use the [conditional result and its failure case](reference-information.md) to define a falsifiable comparison. |

## 1. What the prior work rules out

The [positioning note](related-work.md#closest-challenges-to-the-claim) links the relevant papers. Three findings materially change the initial assessment.

- **An unseen cell is already a research design.** Wang, Allen, Vul and Fan (CogSci 2022, Fig. 1) crossed three masses with two environments, exposed participants to five combinations and tested the sixth. The first test placement precedes launch, though later test trials provide feedback. Replacing a ball by a robot would not resolve this overlap. Our protocol withholds all target transitions throughout scoring.
- **Decision sufficiency already has a language and theory.** Wei et al. distinguish what is required to identify physical mechanisms, predict responses and select an action. Chen et al. remove common components of action-conditioned futures. The specific open priority question concerns the exact worst-case formula over objectives revealed after compression, including its randomized branch.
- **Decision alignment and feature competition are active topics.** D-JEPA learns relations between candidates. Pendharkar studies the loss of useful signals under predictive objectives. Cui et al. develop a spectral account of JEPA. A further generic demonstration that prediction error and regret can disagree would be weak.

This was a targeted search across computational cognitive science, latent world models, decision theory, matrix completion and effect heterogeneity. Full papers were used for the physical design and the statistical identity. Some recent manuscripts were accessible only through indexed abstracts or section extracts, including Wei et al. and Counterfactual Quotient Models. Absence of an identical formula in that material cannot establish novelty.

## 2. Mathematical audit

| Item in the [original derivation](theory.md) | Assessment |
| --- | --- |
| Lemma 1 | Correct under the stated order of play. A private random draw is essential for the mixed guarantee. This is a standard binary minimax calculation. |
| Proposition 2 | Correct for two plans, bounded compatible contrasts, unrestricted decoders and the Euclidean unit ball. The order of the two suprema can change. There is no general exchange of a minimum with a supremum. Stationarity supplies the lower bound for the quadratic branch. |
| Corollary 3 | The ray criterion concerns the existence of a common optimal plan for each weight. A zero contrast permits either choice. Requiring identical tie-broken outputs would be stricter. For a finite goal list, use that list. |
| Hard-stop example | The four gain products, both regret values and the three single-edge deletions check out. An elementary transient estimator solves it. It demonstrates loss of information from terminal summaries. |
| Product reconstruction | The alternating path calculation is a rank-one completion rule. The error budget assumes bounded departures from that rule. Physical validity is open. |
| Separation penalty | A collision can be costly under a specified perturbation. Enforcing distance alone need not make a linear readout work, and changing coordinates can change that distance. Keep this penalty exploratory. |

### A counterexample to treating the bound as a model guarantee

Suppose three unit action contrasts in a plane have angles of zero, 120 and 240 degrees and share one memory record. Proposition 2 gives the best deterministic worst-case regret $\sqrt{3}/2$ because the diameter is $\sqrt{3}$. Now restrict the decoder to predicting one vector $\hat d$ and choosing by the sign of $w^\top\hat d$, as in the proposed pipeline.

For any nonzero $\hat d$ at least one of the three contrasts $u$ has $u^\top\hat d<0$. They span the plane and sum to zero. Set $w=u$. The prediction chooses the wrong plan and incurs regret one. An identically zero prediction with a fixed tie rule also has worst-case regret one. Regret cannot exceed one here. Thus even the best decoder of the proposed form can be strictly worse than the bound for an unrestricted decision rule.

The earlier bound remains valid. It describes the information available to a decoder. We must measure the loss of the actual decoder separately.

## 3. A direct alternative can match every deployed decision

Write the frozen prediction and physical readout as $f(I,c)=L(P(M(I),c))$, suppressing the time indices. A network predicting physical outcomes directly can implement this composite map. With a linear readout even the last two affine layers can be merged when adjacent. The choice uses only $f(I,a)-f(I,b)$. This is an existence argument for a sufficiently rich class. It makes no claim that finite data or optimization will find it.

The proposed memory wiring also admits a shortcut. On one path, each of the two messages can simply pass through its outer edge and the fusion network already gets the reference. With enough width this is a predictor on a concatenated triple. A role-tagged model receiving all three histories can likewise evaluate the two comparisons. Parameter count, equal input information and generalization to fresh groups matter.

### What changes when the primary score is average regret?

Let $D=w^\top d_\theta$ be the true cost difference. Condition on a known plan menu. Let $J$ be the evidence reaching a decision rule and let $W$ be the revealed goal. In the following equations $D=W^\top d_\theta$ is random over cases. The distribution is common to all methods. The best **average** regret using $J$ is

$$
\mathcal B(J)=\frac{1}{2}\left(\mathbb E|D|-
\mathbb E\left|\mathbb E[D\mid J,W]\right|\right).
$$

Choosing the first plan costs $[D]_+$ in regret, the second $[-D]_+$. The smaller conditional expectation is half their conditional sum minus half the absolute difference. Taking expectations proves the identity. If $W$ carries no information about $d_\theta$ given $J$, a direct regressor of $\mathbb E[d_\theta\mid J]$ suffices for every such linear goal. Otherwise the conditional regressor must also see $W$.

Let $I$ be all permitted evidence, $M$ a deterministic summary, and $\pi$ the actual rule using only $M,W$. Its expected regret decomposes exactly as

$$
\mathbb E R(\pi)=
\mathcal B(I)+
\big[\mathcal B(M)-\mathcal B(I)\big]+
\big[\mathbb E R(\pi)-\mathcal B(M)\big].
$$

These terms are unavoidable ambiguity, information discarded and decoder excess, respectively. All are nonnegative by nested information and optimality. Substitute the predicted latent futures as an intermediate record to separate predictor loss from readout loss. The risk of a fitted comparison model upper-bounds optimal expected risk for the same information.

In particular, let $I^-$ omit only the reference history. Its value for the first choice is $\mathcal B(I^-)-\mathcal B(I)$. It is strictly positive exactly when, on a set of positive probability given the coarser evidence and goal, the finer conditional mean gap can take both strictly positive and strictly negative values. This is the equality condition in conditional Jensen for absolute value. Improving magnitude estimates without reversing a preference can have zero decision value.

## 4. What evidence would change the verdict?

1. Show that the shared reference can reverse a preference on physically grounded cases with the same two other histories. Compare matched cases and independent groups. A gain in latent accuracy alone is insufficient.
2. Isolate the representation objective at fixed inputs, output bandwidth, supervision and computation. Hold the physical readout fixed in form. Include a direct conditional moment model and a hand-designed transient estimator.
3. Derive and test a predicted change of behavior as source reliability, action-linked nuisance and feature capacity vary. The [analytical example](reference-information.md) exhibits both a success region and a failure region under an idealized objective.
4. Distinguish changes in feature weights from a genuinely new observable. For any proposed low-label benefit, freeze all representations before disclosing the new observable and match downstream labels. Let controls access the same raw pretraining data.

**Stop the architecture claim** if a direct model explains the improvement. Keep a narrower scientific result only if the information boundary, diagnostic or learning principle predicts behavior beyond the constructed example. No broad empirical claim is supported yet.
