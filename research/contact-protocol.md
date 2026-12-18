# P1b · Can a past contact tell us which response transfers?

18 December 2026 · [Direction A](direction-a.md) · [P0 and P1](action-results.md) · Pre-simulation development protocol. All choices below are pilot choices. These data are ineligible for a future confirmatory test.

**Claim to test.** At fixed actions and fixed candidate responses, a change in the onset of a past movement can improve the distribution of forecasts for an unseen pair, if the relation between that onset and transfer is stable. A simple mechanical residual may already extract this information. A change in that relation can be invisible from the support histories. No architectural improvement is assumed.

## 1. Scope relative to existing work

| Work | What is observed or supervised | Relevance to this test |
| --- | --- | --- |
| [LeMémoire](https://arxiv.org/html/2611.38780v1) | Reads executed transitions in the current world across episodes. The prediction loss can be supplemented by a teacher using training dynamics. | A memory can encode hidden dynamics. Here no transition from the queried pair is available even for calibration. |
| [OneWorld](https://arxiv.org/abs/2609.30946) | The reported mechanism interpreter aggregates evidence across action-outcome branches to encourage common physics during video training and sampling. | Consistency between actions has precedent. We test which prior pair's response to use before encountering the target pair. |
| [One Touch, Two Futures](https://arxiv.org/abs/2612.11970) | A factual contact informs another action. Replays share or redraw a local friction field, and a matched score checks update size. | The closest evaluation precedent. Here reliability varies across body–surface pairings. We test full trajectory alternatives, including a change invisible from history marginals. |
| [A²-JEPA](https://arxiv.org/pdf/2612.28528) | Perturbs expert actions in collection and predicts executed actions through inverse dynamics in training. | Our command multiset stays constant. Only the contact transient and its statistical link to transfer vary. |

We inspected accessible method text for LeMémoire, One Touch and A²-JEPA, and the published abstract for OneWorld. The [LeMémoire repository](https://github.com/SadmanPinon/lememoire/blob/120bf9c45089ee17de86e78845c913b79ffa5c53/README.md) lists a pending implementation release. Its project source agrees. We could not verify an official executable release for the other three in the search. No implementation parity or novelty claim follows. Compare the repository's existing predictors directly.

**Single paper outline.** (1) Pose zero-transition transfer. (2) Prove P0's action-specific collision. (3) Show how P1 breaks the collision and when two alternatives remain. (4) Measure the probability assigned to those alternatives under P1b, including a blind change of population. (5) Report earlier negative learning comparisons, limitations and the evidence required before proposing a new JEPA. Keep aggregate decision scores secondary to predicted futures.

## 2. Physics and paired intervention

Keep the P1 platform generator, the informative graph, two commands per record, sampling, initial state, matched sensor noise, independent goals and eight oblique queries. Use new families and randomized local tags, path order, surface roles and actuator orientations. In each family the shared first pair A and separate first pair C have opposite log plateau gains $(-ra,ra)$ with $a=.22$ and a fair orientation $r=\pm1$. The target uses the plateau of either A or C with the original pulsed query envelope. This remains a model of transfer of the plateau. No target trajectory, local probe, sign or alternative is supplied at prediction.

For the two lateral reference commands only, impose unit relative travel rate until sliding. An elastic tangential element stores displacement up to a yield travel $\tau$, then slides at the force cap. At time $t$ during the constant support command the normalized lateral drive is

$$
f_j(t)=G_{0j} e_2\min(t/\tau_j,1).
$$

This is a prescribed, one-way loading experiment with a force plateau. It is inspired by the [linear displacement spring and friction cap](https://docs.lammps.org/latest/granular_tangential_models.html). It is not a closed-loop contact solver. Smaller yield travel means earlier onset of sliding. The simulator integrates the platform motion under the changing force, including drag, at 0.01 s with eight 0.1 s readings. Use the end of each substep for loading. Keep P1 white position noise at 3.5% of the frozen reference scale. The models see positions, commands and local relations. They do not receive forces, deformation, stiffness, onset times or transfer labels.

Let $H$ denote the faster-loading reference ($\tau=.16$ s versus $.36$ s), and $R$ the reference whose plateau transfers. Both are marginally fair. Construct populations with $q=P(R=H)$ equal to .50, .75 (primary) and 1. This is a designed association, not a physical law that faster contacts transfer. There is no claim about natural frequency. Cross both $H$ and $R$ for every evaluation family. Assign each matching cell probability $q/2$, each opposite cell $(1-q)/2$. For a fixed $R$, change $H$ by resimulating the ramps, preserving the target, geometry, resets, commands, noise and goal. This gives exact marginal matching without relabeling trajectories.

**Controls.** At .50 both targets must have exactly the same input distribution. At 1, early motion should strongly distinguish the alternatives. Check that the input at fixed $H$ is identical across both values of $R$, all non-lateral records agree across $H$, and no identifier, slot or command reveals the assignment. Also test zero noise and a halved simulation step for the mechanical calculation. Stop on leakage or invalid physical comparisons.

## 3. A conditional bound and a shift no predictor can detect

Give an oracle the family, both noiseless support tensors $h_A,h_C$, both targets $y_A,y_C$ and the population association. With Gaussian noise $\sigma$ let

$$
w=P(H=C\mid x)=\operatorname{sigmoid}\left(\frac{\|x-h_A\|^2-\|x-h_C\|^2}{2\sigma^2}\right),
\quad p_q=P(R=C\mid x)=1-q+(2q-1)w .
$$

Write $m_q=y_A+p_q(y_C-y_A)$ and $D=\|y_C-y_A\|^2/(4k)$ per $k$ forecast coordinates. Conditional variance gives the lower bound $4p_q(1-p_q)D$. Verify by integrating over the noise and by direct evaluation of the four-cell mixture. Apply separately in raw and frozen projected coordinates.

The input marginal is the same at every $q$ because the two histories always occur with probability one half. Reusing the optimal predictor for $q$ at independence therefore costs $\mathbb E\|m_q-m_{.5}\|^2/k$ over the neutral optimum. This equals the original advantage of $m_q$ over $m_{.5}$ at $q$, by conditional mean orthogonality. Separate within-population calibration from blind transfer. A model cannot detect this shift from the unlabelled histories alone.

## 4. Comparisons before P2

- **Graph and mechanics.** Use an equal-weight rule on the two distinct lateral sources. Estimate their trajectories from the sensor records by inverting the middle and terminal responses. Fit both possible onset orders to lateral positions. Compare their residual likelihoods. Fit one global slope for how strongly to trust this evidence by least squares on training futures alone. No true reference identity is needed. The graph rule shares the same two estimated trajectories but ignores relative evidence when weighting them.
- **Learned controls.** Refit the previous [disagreement JEPA and trajectory predictor](../experiments/evidence/evidence_net.py) and include a direct probabilistic network without matrix composition. Use the two complete routes A and C. Combine repeated axial readings after undoing their command signs. Reuse the shared lateral reading for each of the two shared bridges, then pool the two route-pair forecasts as an equal mixture. Supply the same observations to all methods. Keep the existing 900-update energy training schedule with paired seeds. Use three independent 2,048-family training populations (seeds 721110–721112), one initialization per population and method. Refit separately for each $q$ using sampled records and outcomes. Also apply the .75 fits unchanged to the .50 and 1 populations.
- **Evaluation.** Use 1,024 fresh development families, seed 721230, one paired sensor noise draw, all four cells and 32 forecast draws per learned model. No optimization on this set. Primary metric is MSE of the mean of the eight oblique raw trajectories, normalized by the mean corresponding collision floor. Report frozen projected MSE, a joint energy score on frozen latent action contrasts, estimated probability of the C alternative, calibration at independence and first-choice regret separately. Assign each forecast draw to its nearer true alternative only in evaluation. Use the fixed previous readout for JEPA raw coordinates. Do not select a decoder.
- **Uncertainty.** Average cells within family and average the three fits for each family. Use descriptive paired 95% normal intervals over physical families and report each population separately. The intervals condition on the fits. They are neither independent replications nor confirmatory inference.

**Pilot decision, fixed before simulation.** At .75 require the physical cue to reduce raw and latent MSE versus equal weighting by more than 5% of the corresponding collision scale, with a positive lower interval bound and consistent direction in all three fits. Demand that the residual model refitted under independence assign C probability within .05 of .5 in root mean square. Report the blind shift separately. If the upper descriptive bound on the mechanical excess over the oracle is below .05 of the collision scale in both spaces, stop on this benchmark. Even perfect recovery of that excess is too small by this practical convention. Otherwise require a same-input predictor to improve on simple controls by more than .05 of the collision scale in both spaces without worse joint energy score or loss of null calibration. An oracle gap alone does not open P2. These are development criteria, not publication thresholds.
