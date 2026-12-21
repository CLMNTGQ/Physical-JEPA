# Physical-JEPA

## Which physical histories can a world model recombine?

**Direction A · Physical memory and transfer.** Predict what a familiar body will do in a familiar environment before seeing them interact. Learn from histories on other pairs. Identify what the available evidence cannot determine. The [standing directive](AGENTS.md) keeps the world model central and limits pivots to this question.

[Active manuscript (PDF)](paper/main.pdf) · [LaTeX](paper/main.tex) · [Plan and decisions](research/direction-a.md) · [Original formulation](research/problem.md) · [Training and test specification](research/composition-lock.md) · [Reproduce the memory study](#reproduce-the-memory-study)

### Fixed commands · Can a world model recognize an informative contact?

[Study and decision](research/reliability-results.md) · [Design before simulation](research/reliability-design.md) · [Code and replay](experiments/reliability/README.md) · [Results](results/reliability) · [Paper, section 9](paper/main.pdf)

Two histories predict the same unseen movement. They contain identical commands. Changing the internal settings of one path makes the strongest future identifiable in only one history for 946 of 1,024 development pairs. Stiffness, damping and actuator response vary across families. The predictor receives noisy sensor traces on other pairs.

**The sensor-dependent weights miss the development criteria.** Trajectory MSE falls by 25.8% relative to the earlier disagreement model. A control that uses commands alone to assign weights, while keeping sensor traces in memory, does slightly better. The sensor gate wins one of five paired fits on the energy score. Its intervals narrow by 5.87%, short of the 10% criterion. A separate linear probe detects useful information in both frozen memories. The next question is how well the reported uncertainty predicts actual error in noisy histories. No test set was opened.

### Earlier diagnostic · Which commands reveal an unseen interaction?

[Study and decision](research/preload-results.md) · [Proofs](research/preload-theory.md) · [Prospective protocol](research/preload-lock.md) · [Preload paper (PDF)](paper/preload.pdf) · [LaTeX](paper/preload.tex) · [Reproduce the study](experiments/preload/README.md) · [All tables](results/preload)

The same 18 commands produce the same number of contacts in each matched family. Swapping two of those commands completes an informative path between the body and support of interest. For the strongest query, the number of unambiguous clean futures goes from zero to all 1,024 families. At the smallest force, every future was already determined. With noisy measurements, mean trajectory MSE falls by 97.55% for the physical posterior, 35.96% for the disagreement JEPA and 87.54% for a larger direct network.

**P1c and P1d completed.** The new law uses continuous preload and spring settings. The analysis gives attainable bounds on each action and a local statistical limit near first contact. The evidence supports further work on evaluating physical memory. The learned predictor trails a simple physical route when that route is informative. Keep P2 closed and reserve fresh families for independent confirmation.

### Earlier diagnostic · When does past contact stop predicting transfer?

[Study and decision](research/contact-results.md) · [Prospective protocol](research/contact-protocol.md) · [Short paper](paper/contact.tex) · [Simulation, fitting and audit](experiments/contact/README.md) · [All tables](results/contact)

A body shows two different contact responses. Which one transfers to an unseen surface? We keep the history distribution and both possible futures fixed and vary how often the earlier contact predicts the transferable response. With a 75% association, fitting one coefficient on a mechanical residual reduces raw prediction MSE by 24.68% compared with equal weights. The same frozen estimator increases MSE by 24.81% when that link disappears. This change cannot be detected from unlabelled histories in the constructed populations.

**P1b completed.** The previous JEPA reacts to the association, but trails the physical control on raw and latent forecasts. The mechanical control leaves about 1.05% of the original ambiguity scale above the conditional floor, below the 5% stopping criterion. We close this setting before P2. This motivated the continuous preload study above.

### Earlier diagnostic · Which actions can a physical memory resolve?

[Proof and prospective pilot](research/action-limits.md) · [Results and decision](research/action-results.md) · [Short paper](paper/action-limits.tex) · [Reproduce P0 and P1](experiments/observability/README.md) · [All tables](results/observability)

Two physical worlds give the same sensor histories and the same axial response, yet require different best actions in 219 of 1,024 families. At a fixed budget of 18 commands, moving one lateral command to a reliable second surface reduces noisy lateral MSE by 99.06% for an estimator given the physical law. If either reference could be biased, the two observed responses can reveal an unordered pair of possible futures while leaving their identity unresolved.

**P0 and P1 completed.** The law-aware control leaves less than 1% of the original lateral ambiguity as mean squared error in the reliable case. This meets the 5% stopping criterion in raw and frozen projected coordinates. No new JEPA was trained. Keep the diagnostic and stop architecture development on this setting. The next open question is which observable physical cues can predict reliability before the first action.

### Previous study · When can physical histories agree and still be wrong?

[Results](research/evidence-results.md) · [Uncertainty calculation](research/evidence-theory.md) · [Pilot](research/evidence-pilot.md) · [Locked protocol](research/evidence-lock.md) · [All 30 comparisons](results/evidence/decisions.csv) · [Reproduction](#reproduce-the-evidence-study)

Two paths predict the same unseen response. The model learns to adjust the spread of its action forecasts using their disagreement. Test paths share one of seven pairs, an overlap pattern held out during training. Each domain uses 1,024 new families with matched goals and sensor noise, eight independent training populations and two initializations.

**The candidate misses all four primary forecast margins and all four decision margins.** Disrupting the disagreement input does worsen the joint forecasts in both domains. The effect is negligible on repeated measurements by the locked criterion. Simple physical and learned alternatives remain competitive. The clearest limitation is conditional calibration.

| Fraction of true contrast coordinates inside the range of 20 draws | Spring | Platform |
| --- | ---: | ---: |
| Exact composition, partial overlap | 97.4% | 97.5% |
| Persistent pair effects, partial overlap | 81.2% | 81.1% |
| Both regimes pooled, partial overlap | 89.3% | 89.3% |
| Persistent pair effects, repeated route | 66.6% | 70.0% |

An exchangeable continuous target would fall in this range with probability 19/21. Agreement can conceal a common error. The [next test](research/direction-a.md) asks what information can reveal that error before the robot acts.

### Earlier study · Moving one informative history

A two-stage, action-conditioned JEPA stores four numbers per observed physical pair. Training chains have three pairs. At evaluation the predictor combines three, five or seven histories without any interaction on the target pair or update to its weights. We supply the path order. Two simulators provide planar thrust with drag and a driven nonlinear spring.

**The matrix architecture did not win the primary test.** On seven links, its mean error was higher than the strongest development-selected neural alternative in each domain. Both adjusted intervals for the difference span zero. We retain this result and all seeds. The [paired scores](results/composition/test_comparisons.csv) and [full tables](results/composition/test_scores.csv) also include trace prediction, additive memory, learned recursion, removed links, corrupted input and a physics-based reference.

**A separate way to test memory.** Move one informative history among five internal positions, keeping the required query futures identical across positions. A model that ignores the changed observation receives identical evidence in both versions. We can bound its best possible error even if it is told the two possible futures. Compare each model's worst position against that floor. See [derivation and design](research/relocation.md) and [all results](results/composition/relocation.csv).

| Task | Error floor for a predictor missing the evidence | Matrix model, worst position | Learned recursion, worst position |
| --- | ---: | ---: | ---: |
| Planar platform | 0.120673 | 0.004812 | 0.003793 |
| Spring | 0.447834 | 0.000481 | 0.000457 |

Numbers refer to latent prediction error, not action accuracy. The four planned contrasts for this follow-up were fixed after the architecture study and before drawing 1,024 new families per domain. The full model beats the prediction floor in both at the specified scale. Several architectures do so. The analogous physical decision test is inconclusive on the platform and fails on the spring. The [change-of-scale analysis](results/composition/resolution.csv) is exploratory and reuses these families.

**Limits.** Both mechanics admit exact composition by construction. The memory receives a known ordering of episodes and a familiar set of commands. The target space is learned once from training sensors and shared. This is a controlled sensor study. We make no claim of a general architectural advantage, real-world validation or an external review score.

## Reproduce the evidence study

Use the [shared installation instructions](#run-the-study). The repository suffices to regenerate the complete study. Adjust `JOBS` for available CPU and memory. Outputs default to `.physical-jepa-cache/evidence` and `results/evidence`.

```bash
JOBS=5 bash experiments/evidence/reproduce.sh
git diff -- results/evidence
```

To rescore from the optional frozen archive, place it at the project root and run the following. Checksums cover the 320 model states. The script regenerates training inputs and test families in a temporary directory, checks scores and compares all tables. The archive contains no code or test outcomes.

```bash
python -m zipfile -e Physical-JEPA-Evidence-Frozen.zip .
JOBS=5 bash experiments/evidence/replay.sh
```

The distributed archive has SHA-256 `4b7e13f6a61368d2a7891c2db17e242093e1b9df09fa6ca392bc5cc8aacef3f9`.

## Reproduce the memory study

Use the [shared installation instructions](#run-the-study) and run from the project root. With archived results only, rebuild the eight vector figures, the results macros and the ten-page active paper.

```bash
python experiments/composition/figures.py
python experiments/evidence/figures.py
python experiments/reliability/figures.py
(cd paper && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

A full run regenerates all 180 fitted states and 17 tables. Use an unmodified checkout for comparison. See [training](experiments/composition/model.py), [worlds](experiments/composition/worlds.py), [interventions](experiments/composition/relocation.py) and [verification](experiments/composition/verify.py).

```bash
JOBS=5 bash experiments/composition/reproduce.sh
git diff -- results/composition
```

For the optional frozen replay, extract the companion archive at the project root. This checks 180 model states and two training files, runs scoring in a temporary directory, and compares the output to all 17 tables. A full retraining and this replay passed in the same Linux CPU environment. Results can differ on other software or hardware.

```bash
python -m zipfile -e Physical-JEPA-Memory-Frozen.zip .
bash experiments/composition/replay.sh
```

To build the archive locally after the full run, use `python experiments/composition/bundle.py`. Neither the old archive nor the decoder study is required for the memory experiment.

---

## Previous study · Predictor and decoder compatibility

This study is retained as a diagnostic and an audit trail. The active research direction is above.

### When better latent forecasts lead to worse first decisions

[Research draft](paper/decoder-transfer.tex) · [Results and checks](research/transfer-results.md) · [Transfer test protocol](research/transfer-lock.md) · [Reproduce the study](#run-the-study) · [Review guide](research/independent-review.md)

**Can a robot keep an old cost decoder when it updates its world model?** We test the first plan for a familiar body and environment in a previously unseen combination. The model sees only histories from related pairs. All experiments use simulation.

The predictor update reduces held-out latent mean squared error in all 48 transfer fits. Keeping the original decoder increases mean regret in all three settings. Refitting the decoder on **the same 128 labeled families** recovers much of that increase. The comparison against the complete original system remains inconclusive on sensor inputs.

| Peak-sensitive goal | Initial system | Updated predictor, old decoder | Updated predictor, refit | Reduction relative to old decoder after update |
| --- | ---: | ---: | ---: | ---: |
| Disk pushing, sensors | 0.022053 | 0.056571 | 0.017310 | 69.4% |
| Driven spring, sensors | 0.004354 | 0.006044 | 0.004024 | 33.4% |
| Disk pushing, images | 0.011536 | 0.064964 | 0.008022 | 87.7% |

Regret is extra cost over the best of four plans. Lower is better. The two sensor domains have 384 new physical families each. Sixteen paired initializations and two horizons share those families. The visual adaptation observes the same disk families. This is labeled goal adaptation after pretraining, with a compact model inspired by [LeWorldModel](https://arxiv.org/abs/2603.19312).

**Limits of the result.** Neither sensor system passes its [predefined system margin](results/v2/transfer_design.csv). Each selected comparator's test regret is already smaller than the required gain. Trace prediction with a known cost on the disk and direct nonlinear regression on the spring reach lower observed regret than even a perfect switch between the two matched versions. We make no claim of a stronger general planner, hardware readiness or external replication.

## How we got here

[Original study](results/mechanics_test.csv) · [Initial forecast intervention](research/forecast.md) · [New width tests](results/v2/test_effects.csv) · [Stopping the selector](research/path-decision.md)

The original scalar JEPA loss loses to direct cost prediction in both reduced simulations. A simulator-only intervention on frozen targets gives opposite effects in the two tasks. This prompted the [decoder and capacity experiment](research/decoder-protocol.md). On fresh groups the harmful effect in stance is inconclusive at 8 and 32 dimensions with separately refitted nonlinear decoders. We retained the original negative results. The transfer study asks a distinct question about an actual predictor update.

### Original results with two plans

| Held-out simulation | Groups | JEPA with replicated action effects | Direct cost, same 128 labeled groups | Direct cost, 512 labeled groups |
| --- | ---: | ---: | ---: | ---: |
| Grasp and lift | 416 | 0.061743 | 0.001551 | 0.000939 |
| Alternating stance | 1,024 | 0.027663 | 0.000007 | 0.000004 |

Numbers are mean first-decision regret across five trained initializations. Regret is the extra cost over the best available plan in that world. Lower is better. Units differ by task. The JEPA uses 512 groups of future observations plus 128 groups of cost labels. The 128-label control uses only the latter groups. The full-label comparator was selected on development data and fixed before test evaluation. Both adjusted 97.5% intervals favor it. A known-law observer attains zero regret here.

**Why accuracy can mislead.** In grasping the replicated loss raised accuracy from 37.3% to 67.2% over simple latent prediction. Mean cost per mistake rose from 0.0953 to 0.1880. Overall regret increased slightly.

**A further test, after looking at the results.** Freeze each fitted encoder and cost readout, then replace the forecast with its conditional mean using the simulator. The [intervention](results/substitution.csv) reduced mean grasp regret to 0.052517 and raised mean stance regret to 0.039872. All five seeds agree on each endpoint direction. The [fresh test](research/path-decision.md) limits this claim to the scalar case. Privileged tests are excluded from method rankings.

Both mechanics use the same additive rule and noiseless physical histories. The stance simulation uses a MuJoCo trunk and prescribed contacts. No physical robot was tested. No general method advantage or readiness for deployment is claimed.

## The problem

A robot has walked on a rigid floor with and without a payload. It has also walked on a compliant floor without the payload. On its first visit to the compliant floor **with** the payload, should it choose a short or a long stride?

| Body configuration | Rigid floor | Compliant floor |
| --- | --- | --- |
| Unloaded | Shared reference | Evidence about the floor |
| Loaded | Evidence about the body | **Predict before acting** |

Each known cell contains action and sensor histories. The model sees how the sessions are related and a pre-action observation. It gets **zero transitions** from the missing cell, even for calibration. A decision can select a whole sequence of commands.

## Study history

[Replica theorem and proof](research/replication.md) · [Study design](research/pilot-protocol.md) · [Initial fits](results/finite_mlp.csv) · [Order comparison protocol](research/order-protocol.md) · [Mechanical pilot protocol](research/mechanical-protocol.md) · [Independent check](experiments/exact.py)

The [training design](https://github.com/CLMNTGQ/Physical-JEPA/commit/c24dce917a961b63dc6f9062fc98a936690ed74b), [order comparison](https://github.com/CLMNTGQ/Physical-JEPA/commit/4e333d88953cad41580c1cc57f2d27b12d559db1) and [mechanical test design](https://github.com/CLMNTGQ/Physical-JEPA/commit/debb13fd5e98007d91c15fa466ade76c2a4b9767) are successive project checkpoints. The primary order comparison was [inconclusive](results/order_summary.csv). The [model-ranking diagnostic](results/rankings.csv) also failed its joint criterion. The design documents below record the questions as they evolved.

## The analytical result

> How much predictive capacity does a world model need to keep the physical effect that changes the first decision?

Suppose a light indicates which gait was requested and another sensor identifies the recording session. Neither helps predict slip. Together they can mimic a change in the effect of the command from one session to the next. A predictor with limited output width can give their combination priority over the movement that matters.

The [width theorem](research/capacity.md) counts how many such combinations can displace the useful signal. In the finite model, the smallest width that preserves it at **every** population optimum equals one plus the number of nuisance products that score at least as highly. Width counts standardized, mutually orthogonal future features. Both plans are scored without a shortcut from the histories to the decision.

| Finding | Limit of the claim |
| --- | --- |
| [Three distracting cues can beat the physical signal](research/capacity.md#a-higher-order-reversal) even when every pair loses. In this example the [paired objective reduces the required width from eight to two](research/capacity.md#how-much-can-the-paired-loss-save) at the population optimum. | The count depends on the strength of the cues, their location and the chosen training criterion. |
| [A paired loss](research/paired-objective.md) rewards predictable changes in an action effect when one source history varies. | Training needs conditionally independent, physically coherent records with matching retained evidence. Inference uses one record. |
| [The Bayes rule, direct prediction of squared displacement and an adequate embedding](research/decision-bounds.md) reach the same best expected decision. | A benefit for JEPA with finite data, limited computation or a new observable remains unproven. |

The [critical review](research/review.md) explains why the missing combination alone cannot support a novelty claim. A model can also predict how much a cost changes without ever changing the preferred stride. Both the information available and the actual decision have to be checked.

## Original question

Which parts of past trajectories must a predictive world model retain to choose between actions under a new combination of familiar mechanisms?

The distinction matters when two motions end at the same place. A fast object that hit a stop early and a slow one that just reached it have identical endpoints. Their responses to a new load can differ. The timing of the motion may carry exactly the information the next decision needs.

We study two separate limits.

1. **Available evidence.** Even a perfect learner can face two compatible worlds that demand opposite choices. We derive the cost of this ambiguity for two plans.
2. **Learned memory.** A representation can discard evidence that the full history contained. We propose testing whether predicting a missing trajectory in a shared embedding space preserves this information better than direct alternatives.

The [worked example](research/theory.md#4-a-slider-with-a-hard-stop) gives an exact separation between endpoint and trajectory information. An elementary physical estimator solves that example. The [general result](research/theory.md#3-what-a-goal-independent-record-must-preserve) gives a criterion for merging histories when the goal will be specified later. In the two-plan, linear-cost setting, different magnitudes can be harmless, while a change in direction can force a wrong choice. The open question is whether a learned model can preserve these distinctions in richer dynamics.

## Reading guide

| Note | What it establishes |
| --- | --- |
| [Capacity and simultaneous distractions](research/capacity.md) | Width thresholds, ties, higher-order interactions and a limitation of loss reweighting |
| [Decision bounds](research/decision-bounds.md) | Exact competitors, imperfect forecasts and the role of numerical precision |
| [Paired objective](research/paired-objective.md) | Sampling conditions, population proof, gradients and failure cases |
| [Critical review](research/review.md) | Which claims survive, why a direct predictor can match the decision, and what would change the verdict |
| [Reference information](research/reference-information.md) | The scalar case and its four feature-selection criteria |
| [Problem](research/problem.md) | Information available before action, target quantity, assumptions and failure cases |
| [Theory and proofs](research/theory.md) | Worst-case decision regret, a geometric criterion for sufficient memory and a constructive counterexample |
| [Proposed JEPA](research/method.md) | How source histories condition latent predictions and how predictions determine a choice |
| [Evaluation plan](research/evaluation.md) | Matched comparisons, leakage checks, primary outcome and reasons to abandon a claim |
| [Position in the literature](research/related-work.md) | Closest precedents and the narrower contribution still to be tested |

The [replicated objective](research/replication.md) yields a change of optimal target at marker retention 0.863799 in a constructed distribution. This number has no direct interpretation in a robot. The [fitted-target guarantee](research/forecast.md) instead bounds when an exact forecast suffices for the first decision. Near the change of optimal target, the learned network and the population optimum often disagree.

## Reproduce the algebra

Run from the repository root with Python 3.10 or later, NumPy and SymPy. The checks were run with Python 3.12.16, NumPy 2.3.5 and SymPy 1.14.0.

    python -B research/check_identities.py
    python -B research/check_capacity.py

The [scalar check](research/check_identities.py) verifies the finite probability identities. The [width and loss checks](research/check_capacity.py) use rational calculations, symbolic derivatives and fixed matrices to test the [NumPy objective](research/paired_objective.py). Neither command trains a network or runs a simulator.

## Run the study

Use a fresh checkout with Python 3.12.16 on Linux x86-64. The reported fits used CPU PyTorch 2.8.0. A normal TeX Live installation with Latin Modern, booktabs, geometry, graphicx, fancyhdr, microtype, hyperref, xcolor and AMS packages builds the article.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The preceding commands install the environment for both manuscripts. To build the earlier decoder study, run the following additional commands.

```bash
python experiments/report.py
python experiments/report_v2.py
(cd paper && pdflatex -halt-on-error decoder-transfer.tex && pdflatex -halt-on-error decoder-transfer.tex)
```

The two report commands check the tables and generate six figures. The second runs the deterministic development simulator for Figure 2. Neither trains a model. Keep the original checkout for comparison. The following commands regenerate the CSV files and model caches, including the original study and both extensions.

```bash
JOBS=4 bash experiments/reproduce.sh
JOBS=4 bash experiments/reproduce_width.sh
JOBS=4 bash experiments/reproduce_transfer.sh
python experiments/report_v2.py
git diff -- results
```

For the width experiment alone, an extracted scalar study cache can be passed as the first argument to `reproduce_width.sh`. The transfer study has no dependency on that cache. All scripts should be run from the project root. Numerical differences are possible on another machine. Keep assertions enabled.

### Replay the width and transfer studies

The separate companion archive contains 120 width and 48 transfer checkpoints. Each contains the original and updated predictor for a single fit. To rebuild the archive after both training runs, use `python experiments/package_transfer.py`. To check a supplied archive, extract it at the project root and run the replay.

```bash
python -m zipfile -e Physical-JEPA-Transfer-Frozen.zip .
bash experiments/replay_transfer.sh
```

The replay checks 168 hashes, regenerates simulations, fits the readouts and compares 18 CSVs byte for byte in a temporary directory. It excludes the original ten scalar replays and separate direct bound. A second implementation recalculates peak-goal regret from the stored plan scores and checks bootstrap intervals. See [independent review](research/independent-review.md) for what still requires outside evaluation.

### Replay the original scalar study

With the companion archive extracted in the project root, run the following commands. Alternatively create the same archive after a training run with `python experiments/bridge.py export`. The cache paths below refer to the extracted folder.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/verify_bundle.py Physical-JEPA-Frozen
python experiments/demo.py --cache Physical-JEPA-Frozen/cache
```

Open `Physical-JEPA-Demo.html` in a browser. Choose a compression before seeing either trajectory. Change recording markers, change the reference, inspect an unnecessary switch and try an indistinguishable pair. The guide illustrates selected successes and failures for initialization 500. The explorer includes every held-out grasp group. The [generator](experiments/demo.py) verifies the scores for all five displayed rules against the archived run.

### Test an external policy

Only share `inputs` with an already trained policy. [The interface](experiments/bridge.py) provides an independent copy of a float32 array with shape (2, 220) per decision. Each row represents a candidate. The first 216 values reshape to (3 edges, 2 support plans, 12 times, 3 channels) with edge order 10, 01, 00. The last four are T, S1, S2 and the command sign. See [measurements and costs](research/mechanical-protocol.md). Return two finite costs in candidate order. The smaller wins and a tie chooses A. Use no other record, observation or update.

The example always selects A. Replace `policy` with a stateless callable. Execute from the repository root.

```python
from experiments.bridge import apply_policy
import numpy as np

def policy(pair):
    return pair[:, -1]

predictions = apply_policy("Physical-JEPA-Frozen/inputs/grasp-dev.npy", policy)
np.save("forecasts.npy", predictions)
```

```bash
python experiments/bridge.py score --forecasts forecasts.npy --domain grasp --split dev
```

The control gives development regret 0.333908 in grasping. Use the same domain and split for inputs and scoring. Alternatives are `walk` and `test`. These partitions and their seeds are already known. Reserve fresh independent data for any new confirmatory claim.

### Review of the previous study

The internal target of at least four on every dimension has yet to be verified. The [review guide](research/independent-review.md) separates reproduction, assessment of novelty and evaluation of the six criteria. MicroDuck remains conditional on a reproducible advantage that is measurable with its sensors.
