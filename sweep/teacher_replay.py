"""Recreate missing 5 Hz futures on exposed development families. Evaluation only, no fitting."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import ARMS, FAMILIES, FIT, LOADS, ROOT, TILES, bank, bootstrap, physics, save

PILOT = (320, 321)
FULL = FAMILIES[FIT:]
SEEDS = range(62181, 62186)


def simulate(job):
    from integrate import Bench

    class Recorder(Bench):
        samples = None

        def tick(self):
            hit = super().tick()
            if self.samples is not None:
                self.n += 1
                if self.n % 10 == 0:
                    self.samples.append([
                        *self.d.sensor("imu_ang_vel").data,
                        *self.d.sensor("imu_accel").data,
                        *self.p.get_joint_pos_relative(),
                    ])
            return hit

    assets, family = job
    robot = Recorder(assets)
    data = bank(ROOT / "bank")
    future = np.empty((3, 2, 12, 8, 8, 20), dtype=np.float32)
    i = FULL.index(family)
    _, _, distance, voltage = physics(family)
    for l, load in enumerate(LOADS):
        for r, base in enumerate((62130000, 72130000)):
            seed = base + 100 * family + 14
            snapshot = robot.reset(seed, load / 1000, distance, voltage)
            robot.initial()
            for k, tile in enumerate(TILES):
                robot.tile(tile)
                for a in range(8):
                    robot.restore(snapshot)
                    robot.samples, robot.n = [], 0
                    up, hit, _ = robot.advance(a, 80)
                    assert robot.n == 80 and len(robot.samples) == 8
                    index = (i + FIT, l, r, k)
                    np.testing.assert_array_equal(
                        robot.end().astype("f"), data["xy"][index + (a,)]
                    )
                    assert np.float32(up) == data["upright"][index + (a,)]
                    assert hit == data["hit"][index + (a,)]
                    seq = future[l, r, k, a]
                    seq[:] = robot.samples
                    if a in ARMS:
                        np.testing.assert_array_equal(
                            seq[3:6].ravel(), data["bit_input"][index + (ARMS.index(a),)]
                        )
                    robot.samples = None
    print("Verified family", family, flush=True)
    assert np.isfinite(future).all()
    return future


def teacher_xy(model, future):
    """Privileged branch. Never pass these traces to Forecast.__call__."""
    import torch

    x = ((future - model.mean) / model.std).reshape(-1, 8, 160)
    with torch.no_grad():
        z = model.net.teacher(torch.from_numpy(x)).numpy()
    xy = np.einsum("naj,ajk->nak", z, model.reader) + model.offset
    y = (model.center + xy.astype("f") * model.scale).astype(float) * 1000.0
    return y.reshape(*future.shape[:-2], 2)


def effect(xy):
    # family, load, reset, tile, command, coordinate
    return xy[:, :, :, :1, :, 0] - xy[..., 0]


def rows(future, data, losses):
    from infer import Forecast

    assert future.shape[1:] == (3, 2, 12, 8, 8, 20) and future.dtype == np.float32
    assert len(future) in (len(PILOT), len(FULL)) and np.isfinite(future).all()
    labels = data["xy"][FIT:FIT + len(future)].astype(float) * 1000
    y = effect(labels)
    pred = {}
    for model in ("paired_jepa", "direct_xy"):
        with np.load(ROOT / "results" / f"{model}.npz") as z:
            pred[model] = z[model][:, :len(future)]

    def rms(x):
        return np.sqrt(np.mean(x ** 2))

    for i, seed in enumerate(SEEDS):
        net = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
        teacher = effect(teacher_xy(net, future))
        # Ordinary predictions have no query reset input.
        forecast = effect(pred["paired_jepa"][i, :, :, None])
        direct = effect(pred["direct_xy"][i, :, :, None])
        for key, x in [("teacher", teacher), ("other_reset_teacher", teacher[:, :, ::-1]),
                       ("forecast", forecast), ("direct", direct), ("zero", 0.0)]:
            losses.setdefault(key, []).append(((x - y) ** 2).mean((1, 2, 3, 4)))
        for command in ["all", *range(8)]:
            sl = slice(None) if command == "all" else slice(command, command + 1)
            truth, t, p, d = (x[..., sl] for x in (y, teacher, forecast, direct))
            e_t = t - truth
            e_p = p - t
            cross = 2 * np.mean(e_t * e_p)
            np.testing.assert_allclose(
                rms(e_t) ** 2 + rms(e_p) ** 2 + cross, rms(p - truth) ** 2, atol=1e-10
            )
            yield dict(
                fit=seed, command=command, effect_rms_mm=rms(truth),
                teacher_effect_rms_mm=rms(t), pred_effect_rms_mm=rms(p),
                teacher_rmse_mm=rms(e_t), other_reset_teacher_rmse_mm=rms(t[:, :, ::-1] - truth),
                pred_rmse_mm=rms(p - truth), direct_rmse_mm=rms(d - truth),
                pred_minus_teacher_rms_mm=rms(e_p), twice_cross_mm2=cross,
            )


def score(future, out):
    import torch

    torch.set_num_threads(1)
    losses = {}
    records = list(rows(future, bank(ROOT / "bank"), losses))
    out.mkdir(exist_ok=True, parents=True)
    save(out / "teacher.csv", records)
    manifest = [
        dict(family=f, walks=576, packets=144,
             sha256_float32_le=hashlib.sha256(a.astype("<f4").tobytes()).hexdigest())
        for f, a in zip(FULL[:len(future)], future, strict=True)
    ]
    save(out / "traces.csv", manifest)
    if len(future) == len(FULL):
        # Paired family bootstrap, retaining the five fits and both launches together.
        counts = bootstrap()
        np.testing.assert_allclose(counts.sum(1), 1.0)
        means = {k: np.mean(v, axis=0) for k, v in losses.items()}
        intervals = []
        for a, b in [("forecast", "direct"), ("teacher", "direct"),
                     ("teacher", "forecast"), ("other_reset_teacher", "forecast"),
                     ("other_reset_teacher", "teacher"), ("forecast", "zero")]:
            delta = means[a] - means[b]
            lo, hi = np.quantile(counts @ delta, [0.025, 0.975])
            intervals.append(dict(first=a, second=b, mse_difference_mm2=delta.mean(),
                                  lower_mm2=lo, upper_mm2=hi))
        save(out / "intervals.csv", intervals)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the replay checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="Only families 320 and 321")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    ids = PILOT if args.pilot else FULL
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        future = np.stack(list(pool.map(simulate, [(args.assets, f) for f in ids])))
    score(future, args.out)
