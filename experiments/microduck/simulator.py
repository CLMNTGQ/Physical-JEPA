"""CPU MicroDuck walking experiment. Only the simulator owns the physical settings."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

POLICY_SHA = "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a"
# vx, vy in m/s, yaw rate in rad/s.
COMMANDS = np.array(
    [
        [0.20, 0.0, 0.0],
        [0.25, 0.0, 0.65],
        [0.28, 0.0, -0.75],
        [0.28, 0.0, 0.75],
        [0.24, 0.0, -0.5],
        [0.0, 0.0, 1.0],
        [0.30, 0.0, 0.0],
        [0.23, 0.0, 1.20],
    ]
)
TICKS = 80
SAMPLE = np.arange(9, TICKS, 10)
# Sections of the full observation. No pose or contact labels in the sensor stream.
NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gx", "gy", "gz", "ax", "ay", "az"]
NAMES += [f"joint{i}" for i in range(14)]
PAD = ((0.020, 1.0), (0.065, 0.55))


def scene(folder, source):
    """Replace the infinite plane with two level boxes meeting at x=0."""
    tree = ET.parse(source)
    world = tree.find("worldbody")
    world.remove(world.find("geom[@name='floor']"))
    for name, x, color in (("start", -1.5, "0.33 0.42 0.50 1"), ("pad", 1.5, "0.1 0.62 0.58 1")):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            size="1.5 2 .04",
            pos=f"{x} 0 -.04",
            priority="2",
            friction="1 .005 .0001",
            solref=".02 1",
            rgba=color,
        )
    tree.find("visual/global").attrib.update(offwidth="1200", offheight="900")
    folder = Path(folder)
    for name in ("robot_groundcontact.xml", "assets"):
        (folder / name).symlink_to(source.parent / name)
    xml = folder / "two_tiles.xml"
    tree.write(xml)
    return xml


def angles(m):
    return np.array(
        [
            np.arctan2(m[2, 1], m[2, 2]),
            np.arctan2(-m[2, 0], np.hypot(m[2, 1], m[2, 2])),
            np.arctan2(m[1, 0], m[0, 0]),
        ]
    )


class Duck:
    def __init__(self, assets):
        root = Path(assets).resolve()
        rl, walk = root / "microduck_rl", root / "upstream/velstand.onnx"
        if hashlib.sha256(walk.read_bytes()).hexdigest() != POLICY_SHA:
            raise ValueError("Unexpected velstand policy")
        sys.path[:0] = [str(root / "bam"), str(rl / "scripts"), str(rl / "src")]
        import infer_policy as ip

        self.ip = ip
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = scene(tmp, rl / ip.MICRODUCK_XML)
            self.m, self.d, self.motor, _ = ip.load_mujoco_with_bam(
                str(path), ip.load_bam_model(200, 7.4, None), 0.005, 0.1, 6
            )
            self.p = ip.PolicyInference(
                self.m,
                self.d,
                walking_onnx_path=str(walk),
                bam_ctrl=self.motor,
                use_projected_gravity=True,
                new_cmd_obs=True,
            )
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.p.walking_session = self.p.ort_session = ort.InferenceSession(
            str(walk), so, providers=["CPUExecutionProvider"]
        )
        self.root = self.m.body("trunk_base").id
        self.pad = self.m.geom("pad").id
        self.feet = [self.m.geom(side + "_foot_collision").id for side in ("left", "right")]
        self.mass = self.m.body_mass[self.root]
        self.inertia = self.m.body_inertia[self.root].copy()
        self.damping = self.m.dof_damping.copy()
        self.friction = self.m.dof_frictionloss.copy()
        assert self.m.nu == 15 and self.p.n_joints == 14
        assert np.isclose(mj.mj_getTotalmass(self.m), 0.820658)

    def floor(self, tau, mu):
        self.m.geom_solref[self.pad] = [tau, 1.0]
        self.m.geom_friction[self.pad, 0] = mu
        self.m.geom_rgba[self.pad, :3] = [0.12, 0.60, 0.59] if tau <= 0.03 else [0.86, 0.40, 0.12]

    def tick(self):
        self.p.apply_action(self.p.infer())
        hit = False
        for _ in range(4):
            self.p.bam_delay.apply(self.motor)
            self.motor.update()
            mj.mj_step(self.m, self.d)
            ids = self.d.contact.geom
            if len(ids) and self.pad in ids:
                for a, b in ids:
                    if (a == self.pad and b in self.feet) or (b == self.pad and a in self.feet):
                        hit = True
                        break
        return hit

    def reset(self, seed, load, distance, voltage=7.4):
        rng = np.random.default_rng(seed)
        m, d, p = self.m, self.d, self.p
        self.floor(*PAD[0])
        m.dof_damping[:] = self.damping
        m.dof_frictionloss[:] = self.friction
        # A spherical internal ballast of radius 20 mm at the trunk COM.
        m.body_mass[self.root] = self.mass + load
        m.body_inertia[self.root] = self.inertia + 0.4 * load * 0.02**2
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        self.motor.model.actuator.vin = voltage
        d.qpos[0] = -distance
        d.qpos[2] = 0.125
        d.qpos[p.joint_qpos_indices] = p.default_pose + rng.normal(0, 0.007, p.n_joints)
        p.last_action[:] = 0
        self.motor.reset(d.qpos)
        self.motor.last_ts = d.time
        p.bam_delay = self.ip.BamCommandDelay(3, 6, int(seed))
        p.bam_delay.reset(p.full_targets(p.default_pose))
        mj.mj_forward(m, d)
        p.vel_cmd[:] = 0
        p._update_command()
        for _ in range(int(rng.integers(32, 54))):
            if self.tick():
                raise RuntimeError("The feet reached the evaluation pad during reset")
        return (
            copy.copy(d),
            m.dof_damping.copy(),
            m.dof_frictionloss.copy(),
            p.last_action.copy(),
            copy.deepcopy(p.bam_delay),
            self.motor.q_target.copy(),
            self.motor._prev_motor_torque.copy(),
            self.motor.last_ts,
        )

    def restore(self, snap):
        d, damp, fric, last, delay, target, torque, t = snap
        self.d = self.p.data = self.motor.mujoco_data = copy.copy(d)
        self.m.dof_damping[:] = damp
        self.m.dof_frictionloss[:] = fric
        self.p.last_action = last.copy()
        self.p.bam_delay = copy.deepcopy(delay)
        self.motor.q_target = target.copy()
        self.motor._prev_motor_torque = torque.copy()
        self.motor.last_ts = t

    def run(self, snap, surface, action, hook=None):
        self.restore(snap)
        self.floor(*surface)
        d, p = self.d, self.p
        start = d.xpos[self.root].copy()
        yaw = angles(d.xmat[self.root].reshape(3, 3))[2]
        c, s = np.cos(yaw), np.sin(yaw)
        basis = np.array([[c, -s], [s, c]])
        p.vel_cmd[:] = COMMANDS[action]
        p._update_command()
        assert np.allclose(p.command[:3], COMMANDS[action])
        seq = np.empty((len(SAMPLE), len(NAMES)), np.float32)
        first = TICKS + 1
        minimum = 1.0
        for t in range(TICKS):
            hit = self.tick()
            if hit:
                first = min(first, t + 1)
            rot = d.xmat[self.root].reshape(3, 3)
            minimum = min(minimum, rot[2, 2])
            if hook is not None:
                hook(self, t + 1)
            if t % 10 == 9:
                pos = d.xpos[self.root] - start
                rpy = angles(rot)
                rpy[2] = np.arctan2(np.sin(rpy[2] - yaw), np.cos(rpy[2] - yaw))
                seq[t // 10] = [
                    *list(pos[:2] @ basis),
                    pos[2],
                    *rpy,
                    *d.sensor("imu_ang_vel").data,
                    *d.sensor("imu_accel").data,
                    *p.get_joint_pos_relative(),
                ]
        assert np.isfinite(seq).all() and not d.warning.number.any()
        return seq, first, minimum
