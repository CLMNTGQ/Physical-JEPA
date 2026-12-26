"""Restore historical L0 forks and check the missing post-switch sensor streams."""
import argparse
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
from common import ARMS, FIT, LOADS, ROOT, TILES, bank, physics, save
from readout import verified
from teacher_replay import FULL

MANIFEST = ROOT / "switch_replay" / "manifest.csv"
SHAPE = (3, 2, 12, 2, 8, 2, 20)


def same(x, y):
    x, y = (np.asarray(z, dtype="<f4") for z in [x, y])
    if x.shape != y.shape or x.tobytes() != y.tobytes():
        raise ValueError(f"Mismatch in replay {x.shape} {y.shape}")


def digest(suffix, const, family):
    if suffix.shape != SHAPE or suffix.dtype != np.dtype("<f4") or not np.isfinite(suffix).all():
        raise ValueError(f"Invalid sensors for {family}")
    for j, a in enumerate(ARMS):
        same(suffix[:, :, :, j, a], const[:, :, :, a, 6:])
    return hashlib.sha256(suffix.tobytes()).hexdigest()


def load_verified(prefix_dir, suffix_dir):
    x = verified(Path(prefix_dir), None, 1)
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != (
        "ac77f129ae69757226065275e41ee74f5bda44000f358c2ca87a3c9634f7f3ef"
    ):
        raise ValueError("Unexpected switch manifest")
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["family"]) for r in rows] != list(FULL):
        raise ValueError("Incomplete manifest")
    out = []
    for i, f in enumerate(FULL):
        y = np.load(Path(suffix_dir) / f"{f}.npy", allow_pickle=False)
        if rows[i]["sha256_float32_le"] != digest(y, x[i], f):
            raise ValueError(f"Unverified replay for {f}")
        out.append(y)
    return x, np.stack(out)


def replay(family, const, raw, assets, reverse=False):
    from integrate import Bench

    class Sensors(Bench):
        recording = False

        def tick(self):
            hit = super().tick()
            if self.recording:
                self.counter += 1
                if self.counter % 10 == 0:
                    self.samples.append([*self.d.sensor("imu_ang_vel").data,
                                         *self.d.sensor("imu_accel").data,
                                         *self.p.get_joint_pos_relative()])
            return hit

        def segment(self, act, ticks):
            self.recording, self.counter, self.samples = True, 0, []
            upright, _, _ = self.advance(act, ticks)
            self.recording = False
            if self.counter != ticks:
                raise ValueError("Incorrect clock")
            return upright, np.array(self.samples, dtype="<f4")

    robot = Sensors(assets)
    start = FIT + FULL.index(family)
    _, _, distance, voltage = physics(family)
    vals = np.full(SHAPE, np.nan, dtype="<f4")
    order = slice(None, None, -1 if reverse else 1)
    for l, load in enumerate(LOADS):
        for d, base in enumerate((62130000, 72130000)):
            initial = robot.reset(base + 100 * family + 14, load / 1000, distance, voltage)
            robot.initial()
            for k in range(12)[order]:
                robot.tile(TILES[k])
                for j in range(2)[order]:
                    a = ARMS[j]
                    robot.restore(initial)
                    before, prefix = robot.segment(a, 60)
                    same(prefix, const[l, d, k, a, :6])
                    same(prefix[3:].ravel(), raw["bit_input"][start, l, d, k, j])
                    branch = robot.snapshot()
                    for b in range(8)[order]:
                        robot.restore(branch)
                        after, suffix = robot.segment(b, 20)
                        ix = (start, l, d, k, j, b)
                        same(robot.end(), raw["fork_xy"][ix])
                        same(min(before, after), raw["fork_up"][ix])
                        vals[l, d, k, j, b] = suffix
    digest(vals, const, family)
    return vals


def run(args):
    const = verified(args.prefix, None, 1)
    raw = bank(ROOT / "bank")
    args.out.mkdir(exist_ok=True, parents=True)
    records = []
    for i, f in enumerate(FULL):
        t = time.monotonic()
        dest = args.out / f"{f}.npy"
        if args.resume and dest.exists():
            values = np.load(dest, allow_pickle=False)
            check = dest.with_suffix(".sha256")
            if check.read_text().strip() != digest(values, const[i], f):
                raise ValueError("Incomplete local cache")
        else:
            values = replay(f, const[i], raw, args.assets)
            if f in (FULL[0], FULL[-1]):
                same(values, replay(f, const[i], raw, args.assets, True))
            np.save(dest, values)
            dest.with_suffix(".sha256").write_text(digest(values, const[i], f) + "\n")
        records.append(dict(family=f, prefixes=144, branches=1152, switches=1008,
                            reversed=int(f in (FULL[0], FULL[-1])),
                            sha256_float32_le=digest(values, const[i], f)))
        print(f, "checked in", round(time.monotonic() - t, 2), "s", flush=True)
        if args.pilot:
            return
    save(args.out / "manifest.csv", records)
    if MANIFEST.exists() and MANIFEST.read_bytes() != (args.out / "manifest.csv").read_bytes():
        raise ValueError("Sensor hashes differ from the committed replay")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
