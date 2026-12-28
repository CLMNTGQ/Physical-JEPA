# Prior work and scope of the claim

[Overview](../README.md) · [Problem](problem.md) · [Theory](theory.md) · [Method](method.md) · [Evaluation](evaluation.md)

**28 December 2026** · [INTACT and SADL](intact-sadl.md) examines action recovery, collapse and transfer to an unseen load and support. Includes a code review and frozen-model diagnostics.

Focused review, 16 December 2026. Conference links point to proceedings. An arXiv link identifies the consulted manuscript and makes no claim about peer review. The selection is targeted and cannot establish priority.

## Closest challenges to the claim

The [internal review](review.md) narrows the claim in light of these precedents. The two authors surnamed Wang below refer to different papers.

| Prior work | Overlap and remaining distinction |
| --- | --- |
| [H. Wang, Allen, Vul and Fan, Generalizing physical prediction by composing forces and objects](https://haoliangwang.github.io/assets/papers/Generalizing_physical_prediction_by_composing_forces_and_objects.pdf) · CogSci 2022, Fig. 1 and Procedure | Five mass–environment pairs inform a sixth. The participant chooses before launch, with outcomes subsequently visible. The missing-cell design is a precedent. We isolate the history connecting two other histories and forbid any information from previous target trials. |
| [Wei et al., What Must a World Model Distinguish for Planning?](https://arxiv.org/abs/2609.33030) · arXiv 2026 | Mechanism, response and decision sufficiency, sensitivity to candidate sets and query placement. Our binary analysis asks about minimax regret for objectives revealed after a history is compressed. This distinction alone does not establish priority. |
| [Armstrong, Task-Sufficient Contraction](https://arxiv.org/abs/2610.08884) · arXiv 2026 | Preserving the entire regret profile is a stronger requirement than preserving an optimal binary choice. We analyze the latter and make no rate–regret claim. |
| [Liu et al., D-JEPA](https://arxiv.org/abs/2609.24749) · arXiv 2026 | Decision alignment from relations between candidate futures already exists. The proposed comparison concerns the *additional* action information carried by a particular source history. |
| [T. Wang et al., Denoised MDPs](https://proceedings.mlr.press/v162/wang22c.html) · ICML 2022, [Pendharkar, Predictive Objectives Discard Exogenous Control-Relevant Features](https://arxiv.org/abs/2606.30068) · arXiv 2026, [Li and Song, Invariance Is Not Enough](https://arxiv.org/abs/2612.07779) · arXiv 2026 | Controllability, physical relevance and predictability can come apart. The new example also allows an action-linked nuisance to combine with a reference-linked nuisance. |
| [Cui et al., A Generalization Theory for JEPA-Based World Models](https://arxiv.org/abs/2606.27014) and [Achituve et al., Adaptive Latent Capacity for World Models](https://arxiv.org/abs/2609.32921) · arXiv 2026 | Spectral descriptions and capacity constraints already have precedents. Our finite calculation counts nuisance products above the useful direction for four scores and their proposed weighted variant. |
| [Hines, Diaz-Ordaz and Vansteelandt, Variable importance measures for heterogeneous causal effects](https://arxiv.org/abs/2204.06030) · Section 2.1, [journal version](https://doi.org/10.1093/biomtc/ujaf140) | For a fixed scalar target our proposed score $X$ is their unscaled importance divided by four. A potential contribution lies in optimizing over future features and predicting the effect of this choice on physical decisions. |
| [Gallagher and Guglielmi, Toward Goal-Agnostic Joint-Embedding Predictive Control of Partial Differential Equations](https://arxiv.org/abs/2607.21644) · arXiv 2026 | Using a frozen world model with a physical readout also has prior work. An unseen linear reweighting alone cannot show transfer to a new observable. |

The full scope of each paper should be checked again before submission. The review treats recent indexed manuscripts as competition, independently of publication status.

## Nearby world models

| Source | Relevant precedent | Distinction to test here |
| --- | --- | --- |
| [Yan et al., Scaling to Adapt](https://arxiv.org/abs/2611.38657) · arXiv 2026, Figs. 1–2 | Combinations of familiar mechanisms are held out. Context transitions and the query share the target dynamics. | Require all available transitions to come from **different physical pairs**. Test whether their shared reference permits a first decision without target adaptation. |
| [Pinon et al., LeMémoire](https://arxiv.org/abs/2611.38780) · arXiv 2026 | A JEPA reads a persistent transition memory accumulated in its current world without changing weights. | Give a pooled-memory control all the same cross-world evidence and relation tags. |
| [Z. Zhou et al., LATER](https://arxiv.org/abs/2611.25671) · arXiv 2026 | Candidate actions query earlier evidence that may no longer be visible. | Determine whether a third history sharing neither target factor is needed to interpret the other two. |
| [Goswami et al., EgoExoWM](https://arxiv.org/abs/2612.13857) · arXiv 2026 | An analytical ego model conditions a learned interaction model. | Study which comparisons can be recovered when body response also has to be inferred from separate histories. |
| [Röder et al., DALI](https://proceedings.neurips.cc/paper_files/paper/2025/hash/696996164c52a52b8a162e62574fc9f9-Abstract-Conference.html) · NeurIPS 2025 | A latent context inferred from interaction conditions a Dreamer world model and policy. | Test contextual inference as an alternative to the proposed two-message memory. |
| [Maes et al., LeWorldModel](https://arxiv.org/abs/2603.19312) · arXiv 2026 | End-to-end latent prediction with a distributional regularizer. | A compact JEPA is a useful reference. Our sensor-window predictor is a proposed adaptation. |

[Assran et al., V-JEPA 2](https://arxiv.org/abs/2506.09985) (arXiv 2025) provides the action-conditioned planning precedent. The proposed training recipe borrows the moving target network from [Grill et al., BYOL](https://arxiv.org/abs/2006.07733) (arXiv 2020) and the variance and covariance penalties from [Bardes et al., VICReg](https://arxiv.org/abs/2105.04906) (arXiv 2021). The recipe is a design choice for sensor streams. Its success here remains open.

## Composition and action comparisons

- [Wiedemer et al., Compositional Generalization from First Principles](https://papers.neurips.cc/paper_files/paper/2023/hash/15f6a10899f557ce53fe39939af6f930-Abstract-Conference.html) (NeurIPS 2023) connects compositional generalization to structural assumptions on the data-generating process. [Wang and Huang, WM3C](https://arxiv.org/abs/2505.08361) (arXiv 2025) uses language-guided composable causal components. [H. Zhou et al.](https://arxiv.org/abs/2609.22055) (arXiv 2026) study reuse across compositional tasks in continual learning. Recombining learned mechanisms is an established goal.
- [Wu et al., Fork-JEPA](https://arxiv.org/abs/2611.28350) (arXiv 2026) compares outcomes from two actions at a restored state. [J. Chen et al., Counterfactual Quotient Models](https://arxiv.org/abs/2608.22092) (arXiv 2026) explicitly removes action-independent components while preserving pairwise comparisons. Both motivate a direct action-effect control. Our narrower question is how much choice information survives **cross-pair memory compression**, even when the unobserved action contrast itself cannot be recovered exactly.
- [Sengupta and Wang, One Touch, Two Futures](https://arxiv.org/abs/2612.11970) (arXiv 2026) separates local friction evidence from shared mechanics using an observed touch in the decision context and paired replays. Our primary decision receives zero transitions on the query pair. The distinction between excessive confidence and genuine evidence remains essential.
- [Barreto et al., Successor Features](https://proceedings.neurips.cc/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html) (NeurIPS 2017) separates dynamics from a changing linear reward. [Grimm et al., Value Equivalence](https://papers.nips.cc/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html) (NeurIPS 2020) defines model equivalence through Bellman updates. [Hyeon et al., Action-Sufficient Goal Representations](https://arxiv.org/abs/2601.22496) (arXiv 2026) distinguishes what is sufficient for predicting actions from what is sufficient for predicting values. Our analysis compresses the physical history while a downstream goal is still unknown.

## Mathematical dependencies

| Ingredient | How the note uses it |
| --- | --- |
| [Király and Theran, entry-wise matrix completion](https://proceedings.neurips.cc/paper_files/paper/2013/hash/69a5b5995110b36a9a347898d97a610e-Abstract.html) · NIPS 2013, and [Y. Chen, Xi and Yu, matrix estimation through network flows](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ITCS.2025.36) · ITCS 2025 | Entry recovery, rank-one structure and the graph of known entries are classical comparison points. The product ratio and the alternating path rule are elementary instances. |
| [Stoye, Minimax Regret Treatment Choice with Incomplete Data and Many Treatments](https://stoye.economics.cornell.edu/docs/ManyTreatments.pdf) · 2006 manuscript | The binary equalization argument is standard decision theory under ambiguity. We work out its geometric form for a record queried with an unknown linear objective. |
| [Skalse et al., Invariance in Policy Optimisation and Partial Identifiability in Reward Learning](https://proceedings.mlr.press/v202/skalse23a.html) · ICML 2023 | A reminder to specify what is identifiable from preferences. Here the feature weights are revealed to the decision maker and the action contrast is hidden. |
| [Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511) · arXiv 2021 | The optional rank argument requires exchangeable calibration units. Its scope is marginal coverage for the measured target. |

## Tools for the width analysis

The [capacity calculation](capacity.md), [decision bounds](decision-bounds.md) and [training objective](paired-objective.md) use established tools. Their roles delimit the claim.

| Tool and precedent | Role in this proposal |
| --- | --- |
| [Fan, On a Theorem of Weyl Concerning Eigenvalues of Linear Transformations I](https://pmc.ncbi.nlm.nih.gov/articles/PMC1063101/) (1949) and [Won, Zhou and Lange, Orthogonal Trace-Sum Maximization](https://pmc.ncbi.nlm.nih.gov/articles/PMC8589322/) (2021), Eq. 2.1 | The sum of the leading eigenvalues solves the orthonormal trace problem. The model-specific work lies in finding the weights for every product of channels and converting the cutoff to a decision cost. |
| [Reiß and Wahl, Non-asymptotic upper bounds for the reconstruction error of PCA](https://arxiv.org/abs/1609.03779) | Projection error and excess risk have a substantial literature. Here a deterministic score deficit controls one useful direction. We derive no finite-sample rates for world models. |
| [Grandjacques, Delinchant and Adrot, Pick and Freeze estimation of sensitivity index for static and dynamic models with dependent inputs](https://www.numdam.org/article/JSFS_2016__157_2_65_0.pdf) (2016) and [Hines et al.](https://arxiv.org/abs/2204.06030) | Conditional replication and variance-based variable importance are established ideas. For the proposed loss the observable contrast is itself learned. Its target-dependent squared term must be removed to obtain the desired population objective. |
| [Ermolov et al., Whitening for Self-Supervised Representation Learning](https://arxiv.org/abs/2007.06346) and [Weng et al., An Investigation into Whitening Loss for Self-supervised Learning](https://arxiv.org/abs/2210.03586) | Whitening and rank constraints have precedents as ways to prevent collapse. Our proof assumes a hard covariance constraint. The implementation uses a fixed whitened basis and an orthonormal projection. Neither offers a convergence theorem for a neural target encoder. |

[Fork-JEPA](https://arxiv.org/abs/2611.28350) is especially relevant to the action comparison. Here the two action futures supply one contrast **within** a record. The added conditional replication **across** records measures how that contrast changes when one source varies. Sharing the remaining observed evidence can be a strong data requirement.

## What remains a research question

The candidate contribution is a [width threshold](capacity.md) for which action effect a limited predictor preserves and a [paired objective](paired-objective.md) that admits the same analysis under explicit conditions. The geometric result and the clipped-motion example support the diagnosis. Priority of the exact results is open. An empirical claim requires the comparisons in the [evaluation plan](evaluation.md).

For later hardware work, Pollen Robotics documents [MicroDuck simulation](https://github.com/pollen-robotics/microduck_rl) and [sensor access in the runtime](https://github.com/pollen-robotics/microduck/blob/main/docs/design/robotd-design.md). These resources establish a possible route to data collection. They do not establish transfer to the robot.
