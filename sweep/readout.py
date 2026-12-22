"""Fixed diagnostic readouts of verified true futures. No forecasting or optimization loop."""

import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import FIT, ROOT, bank, bootstrap, save
from teacher_replay import FULL, SEEDS, simulate


def verified(cache, assets, jobs):
    """Use only the original 32 development traces in canonical family order."""
    manifest = ROOT / "diagnostic/traces.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != (
        "5d2b57d5d7888cf394c6790399fbe99b28f7783186073c0ed37c2044f50bd92e"
    ):
        raise ValueError("Unexpected trace manifest")
    with manifest.open() as stream:
        hashes = {int(r["family"]): r["sha256_float32_le"] for r in csv.DictReader(stream)}
    if cache is None:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            traces = list(pool.map(simulate, [(assets, f) for f in FULL]))
    else:
        traces = [np.load(cache / f"{f}.npy", allow_pickle=False) for f in FULL]
    for f, x in zip(FULL, traces, strict=True):
        if (x.shape != (3, 2, 12, 8, 8, 20) or x.dtype != np.dtype("<f4")
                or hashlib.sha256(x.tobytes()).hexdigest() != hashes[f]):
            raise ValueError(f"Incorrect or unverified future for family {f}")
    return np.stack(traces)


def representations(traces):
    """Compute each code independently of labels using the model's archived transform."""
    import torch
    from infer import Forecast

    torch.set_num_threads(1)
    raw = traces.reshape(32, 3, 2, 12, 8, 160).astype(float)
    yield "mean", "", None, None
    yield "raw", "", raw, None
    for seed in SEEDS:
        matrix = np.random.default_rng(seed).standard_normal((160, 32)) / np.sqrt(160)
        yield "project", seed, raw, matrix
        model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
        x = ((traces - model.mean) / model.std).reshape(-1, 8, 160)
        with torch.no_grad():
            code = model.net.teacher(torch.from_numpy(x)).numpy()
        yield "teacher", seed, code.reshape(32, 3, 2, 12, 8, 32).astype(float), None


def splits():
    for start in (0, 16):
        evaluation = np.arange(start, start + 16)
        fitting = (evaluation + 16) % 32
        for load in range(3):
            for tile in range(1, 12):
                pair = load * 12 + np.array([0, tile])
                keep = np.setdiff1d(np.arange(36), pair)
                yield fitting, evaluation, keep, pair


def standardize(train, test):
    center = train.mean(1, keepdims=True)
    scale = train.std(1, keepdims=True)
    scale[scale == 0] = 1
    return (train - center) / scale, (test - center) / scale


def ridge(x, y, test, projection=None):
    """Arrays are batched by command. The first two axes are command and example."""
    offset = y.mean(1, keepdims=True)
    x, test = standardize(x, test)
    if projection is not None:
        x, test = standardize(x @ projection, test @ projection)
    d = x.shape[-1]
    x, test = x / np.sqrt(d), test / np.sqrt(d)
    xt = x.swapaxes(-2, -1)
    w = np.linalg.solve(xt @ x + 0.05 * np.eye(d), xt @ (y - offset))
    return test @ w + offset


def layout(x):
    # family, load × tile, reset, command, coordinate
    return x.swapaxes(2, 3).reshape(32, 36, 2, 8, -1)


def truth(xy):
    values = layout(xy)
    base = values[:, np.repeat([0, 12, 24], 12)]
    return np.stack((base, values), axis=2)


def predict(x, y, projection=None):
    """The same fold and pair-specific reader handles both A and B."""
    out = np.full((32, 36, 2, 2, 8, 2), np.nan)
    features = None if x is None else layout(x)
    labels = layout(y)

    def batch(arr):
        return arr.reshape(-1, 8, arr.shape[-1]).swapaxes(0, 1)

    for fit, test, keep, pair in splits():
        tr = np.ix_(fit, keep)
        yfit = batch(labels[tr])
        assert yfit.shape == (8, 1088, 2)
        if features is None:
            p = np.broadcast_to(yfit.mean(1, keepdims=True), (8, 64, 2))
        else:
            p = ridge(batch(features[tr]), yfit, batch(features[np.ix_(test, pair)]), projection)
        a, b = pair
        out[test, b] = p.swapaxes(0, 1).reshape(16, 2, 2, 8, 2)
        if b == a + 1:
            out[test, a] = out[test, b, :1]
    assert np.isfinite(out).all()
    return out


def signed(x):
    return x[:, :, 0, :, :, 0] - x[:, :, 1, :, :, 0]


def diagnostics(t, p):
    """Return family-level losses for paired inference and command-level reporting."""
    d = signed(t)
    rows = {}
    for label, h in [("same", p), ("cross", p[:, :, :, ::-1])]:
        z = signed(h)
        rows[label] = {
            "effect": ((z - d) ** 2).mean((1, 2)),
            "xy": ((h - t) ** 2).mean((1, 2, 3, 5)),
        }
    return rows


def uncertainty(groups):
    draws = bootstrap()
    for arm in ("same", "cross"):
        for metric in ("effect", "xy"):
            per_family = {key: np.mean([r[arm][metric] for r in runs], (0, 2))
                          for key, runs in groups.items()}
            for a, b in [("teacher", "raw"), ("teacher", "project"), ("teacher", "mean"),
                         ("raw", "mean"), ("project", "mean")]:
                delta = per_family[a] - per_family[b]
                lo, hi = np.quantile(draws @ delta, [0.025, 0.975])
                yield dict(launch=arm, metric=metric, first=a, second=b, mse_gap_mm2=delta.mean(),
                           low_mm2=lo, high_mm2=hi, first_half=delta[:16].mean(),
                           second_half=delta[16:].mean())


def signal(d):
    for a in ["all", *range(8)]:
        x = d if a == "all" else d[..., a:a+1]
        power = np.mean(x**2)
        stable = np.mean(x[:, :, 0] * x[:, :, 1])
        noise = 0.5 * np.mean((x[:, :, 0] - x[:, :, 1])**2)
        np.testing.assert_allclose(power, stable + noise, atol=1e-10)
        yield dict(command=a, power_mm2=power, repeat_product_mm2=stable,
                   half_difference_power_mm2=noise)


def evaluate(traces, out):
    xy = bank(ROOT / "bank")["xy"][FIT:].astype(float) * 1000
    target = truth(xy)
    report, groups = [], {}
    for mode, seed, features, projection in representations(traces):
        pred = predict(features, xy, projection)
        stats = diagnostics(target, pred)
        groups.setdefault(mode, []).append(stats)
        for act in ["all", *range(8)]:
            sl = slice(None) if act == "all" else slice(act, act + 1)
            row = dict(model=mode, seed=seed, command=act)
            for launch, metrics in stats.items():
                for name, loss in metrics.items():
                    row[f"{launch}_{name}_rmse_mm"] = np.sqrt(loss[:, sl].mean())
            report.append(row)
        print(mode, seed, report[-9], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "scores.csv", report)
    save(out / "contrasts.csv", list(uncertainty(groups)))
    save(out / "repeatability.csv", list(signal(signed(target))))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for diagnostic checks")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path, help="Verified 320.npy to 351.npy, one per family")
    source.add_argument("--assets", type=Path, help="Regenerate all traces with the pinned assets")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(verified(args.cache, args.assets, args.jobs), args.out)
