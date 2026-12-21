# Physical-JEPA

**[Read the paper (PDF)](paper/main.pdf)** · *Can a World Model Predict the Effect of a Floor Change?*

MicroDuck has crossed two surfaces empty and one of them with a payload. Can a world model predict its **first loaded crossing of the other surface**?

Our joint-embedding predictive architecture (JEPA) uses inertial and joint measurements from earlier walks in MuJoCo to forecast 1.6 seconds of motion for each of eight commands.

**Paper result.** The model underestimated the effect of the floor. For one command, it predicted a **1.26 mm** change in forward travel versus **5.24 mm** in simulation (root mean square across 128 held-out development families). Weighting past walks by sensor readings missed the 5% improvement target against both baselines.

![MicroDuck in MuJoCo. Three observed walks show the robot loaded on floor R, empty on R and empty on B. The loaded walk on B is held out for scoring.](paper/figures/histories.jpg)

**Follow-up.** The [projection study](research/projection-audit.md) shows where the signal weakens. Compressing the trajectory reduces the estimated effect of the floor, and the predictor reduces it further.

**Companion paper · Study 2.** [Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf) asks when a robot should trade progress toward its goal for a better observation.

[Reproduce the study](experiments/microduck/README.md) · [Results](research/microduck-results.md) · [Paper source](paper/main.tex) · [Next steps](nextstep.md)

<details>
<summary>Research notes and credits</summary>

[Experimental design](research/microduck-design.md) · [Architecture decisions](ADR/README.md) · [AI decisions](AIDR/README.md) · [Earlier project overview](https://github.com/CLMNTGQ/Physical-JEPA/blob/ede327b3a2ec01cdbf9316c8b5d689d9e1cd21a9/README.md)

MicroDuck meshes © [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl), unmodified. MuJoCo renderings under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

</details>
