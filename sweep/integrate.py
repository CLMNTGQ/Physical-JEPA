"""MuJoCo sweep v1. Substeps, policy memory, command queue and actuator history are shared."""

import argparse
import copy
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import ARMS, FAMILIES, LOADS, ROOT, TILES, pack, physics, validate

if not (ROOT / "simulator.py").exists():
    sys.path.insert(0, str(ROOT.parent / "experiments/microduck"))
from simulator import COMMANDS, Duck, angles


class Bench(Duck):
    def tile(self, t):
        tau, z, mu = t
        self.floor(tau / 1000.0, mu)
        self.m.geom_solref[self.pad, 1] = z

    def snapshot(self):
        return (
            copy.copy(self.d),
            self.m.dof_damping.copy(),
            self.m.dof_frictionloss.copy(),
            self.p.last_action.copy(),
            copy.deepcopy(self.p.bam_delay),
            self.motor.q_target.copy(),
            self.motor._prev_motor_torque.copy(),
            self.motor.last_ts,
        )

    def advance(self, act, n, packet=False):
        self.p.vel_cmd[:] = COMMANDS[act]
        self.p._update_command()
        assert np.allclose(self.p.command[:3], COMMANDS[act])
        hit = 81
        up = 1.0
        samples = []
        start = self.d.time
        for i in range(1, n + 1):
            if self.tick():
                hit = min(hit, i)
            up = min(up, self.d.xmat[self.root, 8])
            if packet and i in (40, 50, 60):
                samples.extend(
                    [
                        *self.d.sensor("imu_ang_vel").data,
                        *self.d.sensor("imu_accel").data,
                        *self.p.get_joint_pos_relative(),
                    ]
                )
        assert abs(self.d.time - start - n * 0.02) < 1e-10 and not self.d.warning.number.any()
        return up, hit, samples

    def initial(self):
        self.start = self.d.xpos[self.root, :2].copy()
        yaw = angles(self.d.xmat[self.root].reshape(3, 3))[2]
        c, s = np.cos(yaw), np.sin(yaw)
        self.basis = np.array([[c, -s], [s, c]])

    def end(self):
        return (self.d.xpos[self.root, :2] - self.start) @ self.basis


def init(assets):
    global b
    b = Bench(assets)


def histories(f, d, v):
    # The first and middle edges are unchanged across tiles. Only the first depends on target load.
    loads, refs, _, _ = physics(f)
    h = np.empty((3, 12, 3, 3, 2, 8, 20), np.float32)
    for i in range(3):
        for j in range(3):
            edge = 3 * i + j
            for l in range(3) if j == 0 else [0]:
                snap = b.reset(
                    62130000 + 100 * f + edge, LOADS[l] / 1000 if j == 0 else loads[i], d, v
                )
                for k, t in enumerate(TILES if j == 2 else (refs[i],)):
                    a = np.empty((2, 8, 20), np.float32)
                    for q, act in enumerate((5, 2)):
                        b.restore(snap)
                        b.tile(t)
                        b.p.vel_cmd[:] = COMMANDS[act]
                        b.p._update_command()
                        for n in range(80):
                            b.tick()
                            if n % 10 == 9:
                                a[q, n // 10] = [
                                    *b.d.sensor("imu_ang_vel").data,
                                    *b.d.sensor("imu_accel").data,
                                    *b.p.get_joint_pos_relative(),
                                ]
                        assert not b.d.warning.number.any()
                    h[l if j == 0 else slice(None), k if j == 2 else slice(None), i, j] = a
    assert np.isfinite(h).all()
    return h


def collect(job):
    f, out, sources = job
    dest = out / f"{f}.npz"
    if dest.exists():
        with np.load(dest) as z:
            validate(z, f)
            assert not sources or "history" in z
        return f
    _, _, dist, voltage = physics(f)
    shape = (3, 2, 12)

    def array(*dims):
        return np.empty(shape + dims, np.float32)

    xy, up, hit = array(8, 2), array(8), np.empty(shape + (8,), np.int16)
    obs, post, steady = array(2, 60), array(2, 8, 2), array(2, 8)
    replays = 0
    for l, mass in enumerate(LOADS):
        for r, base in enumerate((62130000, 72130000)):
            seed = base + 100 * f + 14
            snap = b.reset(seed, mass / 1000, dist, voltage)
            b.initial()
            for k, t in enumerate(TILES):
                ix = (l, r, k)
                b.tile(t)
                for a in range(8):
                    b.restore(snap)
                    if a in ARMS:
                        arm = ARMS.index(a)
                        before, h, packet = b.advance(a, 60, True)
                        obs[ix + (arm,)] = packet
                        branch = b.snapshot()
                        for v in range(8):
                            b.restore(branch)
                            after, h2, _ = b.advance(v, 20)
                            post[ix + (arm, v)] = b.end()
                            steady[ix + (arm, v)] = min(before, after)
                            if a == v:
                                xy[ix + (a,)] = b.end()
                                up[ix + (a,)] = min(before, after)
                                hit[ix + (a,)] = min(h, 60 + h2)
                    else:
                        level, h, _ = b.advance(a, 80)
                        xy[ix + (a,)] = b.end()
                        up[ix + (a,)] = level
                        hit[ix + (a,)] = h
                if f in (256, 271, 320, 351):
                    # From a fresh reset, repeat one intact command without branching.
                    b.reset(seed, mass / 1000, dist, voltage)
                    b.tile(t)
                    a = ARMS[r]
                    level, h, _ = b.advance(a, 80)
                    np.testing.assert_array_equal(b.end().astype("f"), xy[ix + (a,)])
                    assert h == hit[ix + (a,)] and np.float32(level) == up[ix + (a,)]
                    replays += 1
                if k:
                    assert (hit[ix] == hit[l, r, 0]).all()
                    absent = hit[ix] > 80
                    np.testing.assert_array_equal(xy[ix][absent], xy[l, r, 0][absent])
                    for j, a in enumerate(ARMS):
                        if hit[ix + (a,)] > 60:
                            np.testing.assert_array_equal(obs[ix + (j,)], obs[l, r, 0, j])
    row = dict(
        id=np.array(f),
        settings=np.array([dist, voltage]),
        xy=xy,
        upright=up,
        hit=hit,
        bit_input=obs,
        fork_xy=post,
        fork_up=steady,
        replays=np.array(replays),
    )
    validate(row, f)
    if sources:
        row["history"] = histories(f, dist, voltage)
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **row)
    tmp.replace(dest)
    return f


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--sources", action="store_true")
    p.add_argument("--only", type=int, nargs="+")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ids = FAMILIES if not args.only else args.only
    assert set(ids) <= set(FAMILIES)
    t = time.monotonic()
    with ProcessPoolExecutor(args.jobs, initializer=init, initargs=(args.assets,)) as pool:
        for i, f in enumerate(pool.map(collect, [(f, args.out, args.sources) for f in ids])):
            print(i + 1, f, round(time.monotonic() - t, 1), flush=True)
    if not args.only:
        pack(args.out, args.out / "compact")
