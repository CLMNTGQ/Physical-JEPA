"""Small, deterministic physical probes. No neural or cost labels in the source traces.

Group coordinate q = x10 + x01 - x00. It affects different mechanics in each domain.
The gripper uses a nonsmooth velocity update. MuJoCo integrates the planar trunk,
with explicitly prescribed massless stance legs and external contact forces.
"""
from functools import lru_cache

import numpy as np

STEPS = 12
DT = .005


def grasp(q, stroke):
    """Vertical pick-and-lift. Two opposed compliant pads, normal load in N."""
    q = np.asarray(q).ravel()
    normal = stroke/(1+.27*q)  # mm divided by mm/N
    maxdv = 2*.65*normal*DT/.25
    z = np.zeros_like(q)
    v = np.zeros_like(q)
    jaw = 0.
    trajectory, peak = [], np.zeros_like(z)
    for i in range(120):
        speed = .36*np.sin(np.pi*(i+.5)/120)**2
        jaw += speed*DT
        v -= DT*9.81
        v += np.clip(speed-v, -maxdv, maxdv)
        v = np.maximum(v, -z/DT)
        z += v*DT
        peak = np.maximum(peak, abs(v-speed))
        if (i+1) % 10 == 0:
            trajectory.append(np.stack([z/jaw, v/.36, normal/4], 1))
    trace = np.stack(trajectory, 1)
    cost = (z/jaw-1)**2 + .09*(normal/4)**2
    return trace, cost, peak


XML = """<mujoco model="planar-trunk">
<option timestep="0.005" gravity="0 0 -9.81" integrator="Euler"/>
<worldbody>
  <body name="trunk" pos="0 0 0.20">
    <joint type="slide" axis="1 0 0"/>
    <joint type="slide" axis="0 0 1"/>
    <joint type="hinge" axis="0 1 0"/>
    <inertial pos="0 0 0" mass="1" diaginertia=".015 .015 .012"/>
    <geom type="box" size=".11 .04 .06" contype="0" conaffinity="0"/>
  </body>
</worldbody></mujoco>"""


@lru_cache(maxsize=1)
def body_model():
    import mujoco
    model = mujoco.MjModel.from_xml_string(XML)
    assert model.nq == 3 and model.opt.timestep == DT
    return model


def walk(q, drive):
    """Six successive 0.20 s stance phases, alternating fore and aft hip offsets.
    Forces and inertia are normalized by trunk mass. q sets floor stiffness per kg.
    """
    import mujoco
    model = body_model()
    data = mujoco.MjData(model)
    qs = np.asarray(q).ravel()
    trace = np.empty((len(qs), STEPS, 3))
    cost, peak = np.zeros_like(qs), np.zeros_like(qs)
    # Foot speed command rises and falls once per stance.
    commands = drive*(1-.38*np.cos(2*np.pi*(np.arange(40)+.5)/40))
    for j, val in enumerate(qs):
        spring = 510.*np.exp(-.6*val)
        damp = 1.15*np.sqrt(spring)
        mujoco.mj_resetData(model, data)
        state, vel, force = data.qpos, data.qvel, data.qfrc_applied
        max_slip = 0.
        for phase in range(6):
            hip = .036 if phase % 2 == 0 else -.036
            for i, speed in enumerate(commands):
                # Small-angle stance geometry. Extension pushes only in compression.
                compression = .022-state[1]+hip*state[2]
                normal = max(0., spring*compression-damp*(vel[1]-hip*vel[2])) if compression > 0 else 0.
                slip = speed-vel[0] + .20*vel[2]
                traction = max(-.48*normal, min(.48*normal, .18*damp*slip))
                force[0] = traction-.75*vel[0]
                force[1] = normal
                force[2] = -hip*normal-.20*traction-4.8*state[2]-.39*vel[2]
                if normal > 0:
                    max_slip = max(max_slip, abs(slip))
                mujoco.mj_step(model, data)
                if i in (19, 39):
                    trace[j, phase*2+(i==39)] = (state[0]/.45, state[1]/.06, state[2]/.15)
        peak[j] = max_slip
        cost[j] = (state[0]/.45-1)**2 + .04*np.mean(trace[j, :, 2]**2)
        assert np.isfinite(cost[j]) and data.time > 1.199
    return trace, cost, peak


PLANS = dict(grasp=(2.2, 3.8), walk=(.39, .65))


def simulate(domain, q, plans=None):
    """Inputs have arbitrary leading shape. Return (..., plan, time, channel), costs and peaks."""
    if plans is None:
        plans = PLANS[domain]
    q = np.asarray(q, dtype=float)
    assert np.abs(q).max() <= 3.+1e-8
    fn = dict(grasp=grasp, walk=walk)[domain]
    t, c, peak = zip(*(fn(q, plan) for plan in plans))
    return (np.stack(t, 1).reshape(q.shape+(len(plans), STEPS, 3)),
            np.stack(c, 1).reshape(q.shape+(len(plans),)),
            np.stack(peak, 1).reshape(q.shape+(len(plans),)))


if __name__ == '__main__':
    grid = np.linspace(-3, 3, 13)
    for name in PLANS:
        traces, costs, peak = simulate(name, grid)
        print(name, "q, final progress (A,B), cost (A,B), peak slip (A,B)")
        print(np.round(np.column_stack([grid, traces[:, :, -1, 0], costs, peak]), 4))
