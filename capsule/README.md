# Capsule-JEPA

**Can a short message about one physical component still predict what happens when its partner changes?**

[Current architecture](architecture/README.md) · [Mathematical note (PDF)](architecture/Capsule-JEPA.pdf)

## Earlier compression pilot

[Protocol fixed before scoring](DESIGN.md) · [Code](seal_forecasts.py) · [Scores](results/scores.csv) · [Reproduction](#reproduce)

**Four bytes per object retained the frozen JEPA's endpoint accuracy within 1.4% on the four development groups.** Compressing the sensor traces before using the same JEPA needed eight bytes to stay within the preset 5% tolerance. The four-byte capsule also preserved a failure. On a single-mass guide, predicting zero change after replacing the body beat both the compressed and full JEPA.

![The JEPA representation reaches the five percent tolerance at 32 bits. Its body-swap error beats zero change on the mobile guide only.](rates.svg)

[Follow-up at 16 bits](inertia/README.md) · Encoding a response curve improves the same physical operator on both panels. The original JEPA remains stronger on the mobile guide.

## Open a capsule

From this directory run the example with NumPy. It loads a fixed model, two bodies and two supports. It can evaluate either body with either support without a simulator, source histories or training.

```bash
python demo.py --speed 0.42
```

The example uses fit 1801, the first mixed family and its prescribed replacement body. The two support messages stay fixed. At 0.42 m/s, changing the body from `7d581564` to `7d58d563` changes the **predicted** signed effect from −2.9545 to −2.9467 mm. Run without the flag to query all three speeds. See [messages](messages.json) and [the NumPy interface](demo.py).

Each eight-digit hex string represents four binary bytes. One forecast requires a body and one support (8 bytes). Comparing two supports reuses the body (12 bytes). The shared [model and codec](shared.npz) occupy 133,992 bytes on disk and include a sensor encoder, quantizer parameters, predictor and physical reader. The demo exposes both `seal` and `decode`. Only the per-object payload is subject to the rate limit. Model sizes and compute differ across methods.

## Experiment

One body moves on a reference support. Each support also moves under a reference body. Every component supplies two noisy displacement traces at 0.15 and 0.50 m/s. An encoder closes each message independently. The same bytes must answer three later queries at 0.24, 0.42 and 0.60 m/s. These speeds occur during training. The test pairs have no prior interactions.

The model predicts future sensor embeddings. A frozen reader estimates displacements. The primary quantity is the signed support effect D, displacement on A minus displacement on B at 200 ms. The two panels share 384 previously exposed families, split into two blocks. Mixed contains three single-mass laws. Mobile adds a second moving mass and a threshold spring, with a coupling absent from training. The controlled solver was [checked against Démiurge](../mode_test/README.md). Every trajectory starts from reset.

The post-training codec uses a principal component basis for each role. A variance rule favors large variations. A response rule favors variations that also affect the frozen predictor's estimate of D. The latter uses derivatives on training examples only. This experiment measures a learned representation under compression. The JEPA never trained against a bit budget.

## What survives compression?

RMSE of D in mm, averaged in squared units across three commands, six fits and 384 families. The table uses response allocation. The final column gives the largest percentage increase over the full model across the two blocks of each panel.

| Bits per object | Mixed | Mobile | Worst increase |
|---:|---:|---:|---:|
| 4 | 5.326 | 2.085 | 266.33% |
| 8 | 3.673 | 1.780 | 152.77% |
| **16** | **1.838** | **1.314** | **23.41%** |
| 32 | 1.502 | 1.124 | 1.39% |
| 64 | 1.498 | 1.118 | 0.32% |
| 128 | 1.497 | 1.119 | 0.38% |
| Full | 1.497 | 1.115 | — |

The first stable budget meets the 5% tolerance in every group at that budget and every higher tested rate. Both allocations reached it at 32 bits on JEPA codes and 64 bits on input traces. Several other predictors also reached 32 bits. At 32 bits the compressed JEPA's own forecasts differed from its uncompressed forecasts by 0.201 and 0.235 mm RMS. Similar endpoint accuracy does not imply identical forecasts. The finite grid cannot establish an exact minimum. Clipping and quantizer bin changes can make the curves nonmonotone.

### The prespecified 16-bit test

| Predictor | Mixed RMSE (mm) | Mobile RMSE (mm) |
|---|---:|---:|
| Difference-loss JEPA, response allocation | 1.838 | 1.314 |
| Same model, variance allocation | 1.882 | 1.281 |
| Same model, compress sensors first | 1.942 | 1.785 |
| Ordinary JEPA | 2.335 | 1.643 |
| Fixed teacher | 4.659 | 2.483 |
| Matched direct trajectory | 2.347 | 2.247 |
| Direct signed effect | 2.020 | 1.301 |
| Gaussian kernel | 1.386 | 1.845 |
| Zero effect | 5.455 | 1.988 |
| Separate structural control with the equation catalogue | 0.079 | 0.035 |

All coded rows use response allocation except the explicit variance and structural rows. Compressing the learned codes reduced RMSE by 5.35% and 26.38% relative to compressing the sensors first. Both paired MSE differences favor the learned codes in each block. Pointwise 95% intervals are [0.106, 0.682] and [1.191, 1.738] mm². The same network, reader and inputs serve both comparisons. This isolates placement of the codec within one model.

**Both main conjectures failed.** Response allocation improved mixed RMSE by 2.31% over variance allocation and worsened mobile RMSE by 2.62%. The Gaussian kernel led on mixed. On mobile, the signed network had a slightly lower pooled error than the candidate and the paired interval crossed zero. The structural control knows all four possible equations, including the unseen coupling, and estimates parameters and law from each object's own observations. Its large advantage illustrates the value of that prior. It never receives the true parameters or law label.

### Can the same support capsule handle a replacement body?

The evaluator changes only the body, using a fixed permutation within each block and law. It recomputes the target for the donor mass. The score is RMSE of **the change in D**, in mm. Zero change keeps the original prediction unchanged.

| Method | Mixed | Mobile |
|---|---:|---:|
| Zero change | 0.367 | 0.352 |
| JEPA at 16 bits | 0.471 | 0.262 |
| JEPA at 32 bits | 0.450 | 0.215 |
| JEPA at full precision | 0.445 | 0.207 |
| Direct signed effect at 32 bits | 0.246 | 0.139 |

At both 16 and 32 bits JEPA beats zero change on mobile in both blocks and loses on mixed in both. The [exploratory decomposition](AUDIT.md) helps locate the mixed failure. At full precision, the predicted change has an RMS amplitude of 0.334 mm against 0.367 mm measured, yet its projection coefficient on the true change is only 0.181. The model reacts to the new body but much of its response points in the wrong direction. The direct signed model uses the same evidence and predicts that change more accurately.

### A necessary bit count for a stricter task

Fix the partner at 1.30 kg. On the relaxing single-mass law, [65 supports](results/witnesses.csv) have responses separated pairwise by more than 0.2 mm on at least one of the three commands. With a fixed reference, subtracting its displacement preserves each gap. Two such supports sharing one code force a deterministic decoder to give the same answer to the same query. At least one answer must miss by more than 0.1 mm. Six bits encode 64 messages, so **at least seven support bits** are necessary for this uniform tolerance on this set. This bound does not imply that seven bits suffice. The average-error experiment above asks a different question.

## Decision and next test

Keep Capsule-JEPA as a feasibility track. Preserve the [failed original comparison](../research/mode-transfer.md). The [exploratory breakdown by law](results/by_law.csv) isolates a failure before quantization. The full JEPA beats zero change in both blocks at all three speeds for the threshold law and at none of the six other law–speed combinations. For the plain spring, its projected response is negative at all three speeds (−0.584, −0.670, −0.793). Check how the signed effect depends on mass and stiffness before investing in a more elaborate quantizer.

The experiment covers fixed component properties at reset. It does not evaluate recovery of a hidden mechanical state, re-encapsulation during motion, transfers between different models, walking or planning. The reference rig shares the mechanical law within a panel assignment. No inference about universal physical memory follows.

## Reproduce

The reference run uses Python 3.12.16, NumPy 2.3.5 and PyTorch 2.8.0+cpu. Run from this directory. The full script uses six CPU processes, temporary storage and exact comparisons against the original forecast hashes. Library and hardware differences can affect byte-level reproduction. Rebuild the figure separately with Matplotlib 3.10.8.

```bash
python -m unittest -v
bash verify.sh
python figure.py
```

[Packet and prediction hashes](results/predictions.csv) · [Original forecast checks](results/replay.csv) · [Every fit](results/fits.csv) · [Rate thresholds](results/rates.csv) · [All scores](results/scores.csv) · [Paired intervals](results/contrasts.csv) · [Body replacements](results/partner.csv) · [Refinement](results/numerics.csv) · [Packing bounds](results/bound.csv)

In the CSV files, allocation `full` with bits 0 is an uncoded reference. `interventions` denotes the difference-loss JEPA and `sensor_jepa` the same network with compression at its input. `mechanics` is the structural comparison. `zero` supplies both the zero-effect and zero-change errors. Confidence intervals resample paired families within blocks after averaging fit losses. They exclude retraining uncertainty. Donor rotations share records, so change scores are descriptive.

## Related work

[UniPhy](https://arxiv.org/abs/2505.16971) uses material latents to re-simulate objects under new conditions. [Emergent Compositional Communication for Latent World Properties](https://arxiv.org/abs/2604.03266) already queries discrete physical messages with new velocities. Here we separately budget both components, replace one after encoding and check a measurable physical difference. Establishing novelty would require a wider comparison.
