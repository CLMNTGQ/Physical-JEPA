"""Forecast a change of command before the first contact. See research/switch-design.md."""
import argparse
from pathlib import Path

import numpy as np
import torch

from audit_switch import audit, decompose
from common import ARMS, FIT, ROOT, bank, bootstrap, save
from infer import Forecast
from response import PENALTY, center, decode, diff, encode_model, features, fit_kernel, folds, spectral
from source_audit import inputs
from teacher_replay import SEEDS

PREFIX = np.asarray(ARMS)
KEEP = np.arange(8)[None, :] == PREFIX[:, None]
MODELS = ("anchor", "full", "variance", "repeat", "no_anchor", "direct", "zero", "turn")


def gap(x):
    """Last three axes are prefix, suffix and coordinate."""
    ref = x[..., np.arange(2), PREFIX, :]
    return x - ref[..., None, :]


def compose(constants, suffix):
    """Reconstruct eight observations from six prefix samples and two suffix samples."""
    leading = constants.shape[:-3]
    assert constants.shape == leading + (8, 8, 20)
    assert suffix.shape == leading + (2, 8, 2, 20)
    assert np.isfinite(constants).all() and np.isfinite(suffix).all()
    for i, a in enumerate(ARMS):
        np.testing.assert_array_equal(constants[..., a, 6:, :], suffix[..., i, a, :, :])
    source = constants[..., PREFIX, :6, :]
    prefix = np.broadcast_to(source[..., None, :, :], leading + (2, 8, 6, 20))
    return np.concatenate([prefix, suffix], axis=-2)


def kinematics(h, commands, scale):
    """Simple planar turn using only source yaw rates and public commands."""
    yaw = h[..., :, :, 1, -2:, 2].astype(float).mean(axis=(-3, -1))
    gain = (yaw[..., 0] - yaw[..., 1] + yaw[..., 2]) / commands[2, 2]
    speed = commands[:, 0]
    omega = gain[..., None] * commands[:, 2]
    # Integrate each constant turn for the 0.4 s suffix following 1.2 s of prefix.
    angle = 1.2 * omega[..., PREFIX, None] + .2 * omega[..., None, :]
    length = 400 * speed * np.sinc(.2 * omega / np.pi)
    xy = length[..., None, :, None] * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    sensors = np.zeros((*xy.shape[:-1], 20))
    sensors[..., 2] = omega[..., None, :] / scale[2]
    sensors[..., 4] = speed * omega[..., None, :] / scale[4]
    return gap(np.concatenate([sensors, sensors, xy], axis=-1))


def target_values(suffix, positions, scale):
    # family, load, tile, launch, prefix, suffix, 40 sensor and 2 position coordinates
    sensors = (suffix.astype(float) / scale).reshape(*suffix.shape[:-2], 40)
    return np.concatenate([sensors, positions.astype(float) * 1000], axis=-1).swapaxes(2, 3)


def reader(codes, labels):
    """Fit on actual teacher gaps for each of the 16 sequences separately."""
    def organize(x):
        return x.reshape(-1, 16, x.shape[-1]).swapaxes(0, 1)
    x, y = organize(codes), organize(labels)
    mu, bias = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    x = (x - mu) / np.sqrt(32)
    xt = x.swapaxes(-1, -2)
    w = np.linalg.solve(xt @ x + PENALTY * np.eye(32), xt @ (y - bias))

    def apply(z):
        result = (organize(z) - mu) / np.sqrt(32) @ w + bias
        return result.swapaxes(0, 1).reshape(*z.shape[:-1], y.shape[-1])
    return apply


def fit_rule(x, anchor, code_gap, measured_gap):
    """Only training families and training payloads are passed to this function."""
    kernel, _, apply = fit_kernel(x)
    n = len(kernel)
    reg = kernel + PENALTY * np.eye(n)
    read = reader(code_gap, measured_gap)
    zero_anchor = np.zeros_like(anchor)
    specs = {}
    ranks = {}

    def mean(v):
        return v.mean((0, 1, 2, 3))

    def coefficients(v):
        return np.linalg.solve(reg, center(v).mean(3).reshape(n, -1))

    for name, base in (("primary", anchor), ("no_anchor", zero_anchor)):
        err = code_gap - base[:, :, :, None]
        eigdata = center(err).reshape(n, 2, 2, 256)
        repeat, variance = [], []
        for j in range(2):
            p, rank = spectral(eigdata[:, :, j], True)
            v, count = spectral(eigdata[:, :, j], False)
            ranks[name, j] = (rank, count)
            repeat.append(p)
            variance.append(v)
        specs[name] = mean(err), coefficients(err), np.stack(repeat), np.stack(variance)
    direct, offset = coefficients(measured_gap), mean(measured_gap)

    def predict(query, query_anchor):
        k, _ = apply(query)

        def project(patch, projector):
            return np.einsum("nij,ijk->nik", patch.reshape(-1, 2, 256),
                             projector).reshape(query_anchor.shape)

        mu, w, rep, var = specs["primary"]
        base = query_anchor + mu
        patch = (k @ w).reshape(query_anchor.shape)
        bias, w0, rep0, _ = specs["no_anchor"]
        latent = dict(anchor=base, full=base + patch, variance=base + project(patch, var),
                      repeat=base + project(patch, rep), no_anchor=bias + project(k @ w0, rep0))
        result = {}
        for name, v in latent.items():
            v[..., KEEP, :] = 0.
            result[name] = read(v)
        result["direct"] = offset + (k @ direct).reshape(*query_anchor.shape[:-1], 42)
        result["zero"] = np.broadcast_to(offset, result["direct"].shape)
        return result, latent
    return predict, ranks


def forecast(x, anchor, code_gap, measured_gap):
    """Assemble out-of-fold predictions. No targets enter the prediction call."""
    pred = {key: np.full_like(measured_gap[:, :, :, 0], np.nan) for key in MODELS[:-1]}
    latent = {key: np.full_like(anchor, np.nan) for key in MODELS[:5]}
    ranks = []
    for i, (train, test) in enumerate(folds()):
        fn, rank = fit_rule(tuple(v[train] for v in x), anchor[train],
                            code_gap[train], measured_gap[train])
        yh, zh = fn(tuple(v[test] for v in x), anchor[test])
        for dictionary, estimates in [(pred, yh), (latent, zh)]:
            for name, value in estimates.items():
                dictionary[name][test] = value
        for (base, j), (r, v) in rank.items():
            ranks.append(dict(block=320 + 16 * (i // 3), held_load=i % 3, prefix=ARMS[j],
                              base=base, repeat_rank=r, variance_rank=v))
    return pred, latent, ranks


def errors(pred, measured, unchanged_xy, z=None, teacher=None):
    """All arrays here are evaluator-only. Use full precision before computing contrasts."""
    def per_case(x):
        return np.mean(np.square(x), axis=(1, 2, 3, 6))
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(pred[..., KEEP, :], 0, atol=1e-10)
    err = diff(pred[:, :, :, None] - gap(measured))
    xy_error = (pred[..., -2:] + unchanged_xy[..., None, :])[:, :, :, None] - measured[..., -2:]
    result = dict(sensor_80=per_case(err[..., 20:40]), sensor_70=per_case(err[..., :20]),
                  xy_gap_mm=per_case(err[..., -2:]),
                  xy_mm=.5 * (per_case(xy_error) + per_case(xy_error[:, :, :1])))
    if z is not None:
        result["latent"] = per_case(diff(z[:, :, :, None] - teacher))
    return result


@torch.no_grad()
def network(model, h, traces):
    frozen = np.stack([encode_model(model, h[:, :, k]).reshape(32, 3, 8, 32)
                       for k in range(12)], axis=2)
    anchor = .25 * (frozen[..., None, :, :] - frozen[..., PREFIX, None, :])
    samples = ((traces - model.mean) / model.std).reshape(-1, 160)
    codes = model.net.teacher(torch.from_numpy(samples)).numpy().astype(float)
    codes = codes.reshape(*traces.shape[:-2], 32).swapaxes(2, 3)
    return anchor, gap(codes), decode(model, frozen)


def summarize(scores, ranks, observed, out):
    out.mkdir(exist_ok=True, parents=True)
    fits, rows, contrasts, actions = [], [], [], []
    mse = {}
    for (name, metric), items in scores.items():
        data = np.stack(items)  # seed, family, prefix, suffix
        for i, p in np.ndindex(2, 8):
            actions.append(dict(model=name, metric=metric, prefix=ARMS[i], suffix=p,
                                changed=int(not KEEP[i, p]),
                                rmse=np.sqrt(data[:, :, i, p].mean(1)).mean()))
        use = np.ones_like(KEEP) if metric == "xy_mm" else ~KEEP
        per_family = data[..., use].mean(2)
        mse[name, metric] = per_family.mean(0)
        values = np.sqrt(np.stack([per_family.mean(1), per_family[:, :16].mean(1),
                                   per_family[:, 16:].mean(1)], axis=1))
        for seed, (pooled, first, second) in zip(SEEDS, values, strict=True):
            fits.append(dict(model=name, metric=metric, seed=seed, rmse=pooled,
                             block_320=first, block_336=second))
        avg = values.mean(0)
        rows.append(dict(model=name, metric=metric, sequences=int(use.sum()),
                         rmse=avg[0], block_320=avg[1], block_336=avg[2]))
    weights = bootstrap()
    for (name, metric), series in mse.items():
        if name == "repeat":
            continue
        d = mse["repeat", metric] - series
        lo, hi = np.quantile(weights @ d, [.025, .975])
        contrasts.append(dict(reference=name, metric=metric, repeat_minus_reference_mse=d.mean(),
                              low=lo, high=hi, block_320=d[:16].mean(), block_336=d[16:].mean()))
    parts = []
    for key, sl in (("sensor_70", slice(0, 20)), ("sensor_80", slice(20, 40)),
                    ("xy_gap_mm", slice(40, 42))):
        x = diff(gap(observed))[..., ~KEEP, sl]
        product = (x[:, :, :, 0] * x[:, :, :, 1]).mean()
        residual = ((x[:, :, :, 0] - x[:, :, :, 1]) ** 2).mean() / 2
        np.testing.assert_allclose(product + residual, np.square(x).mean())
        parts.append(dict(metric=key, power=np.square(x).mean(), cross_product=product,
                          variation=residual))
    for filename, records in (("summary", rows), ("scores", fits), ("sequences", actions),
                              ("ranks", ranks), ("contrasts", contrasts), ("repeatability", parts)):
        save(out / (filename + ".csv"), records)


def run(constants, suffix, out):
    torch.set_num_threads(1)
    h = inputs()
    feat = features(h)
    data = bank(ROOT / "bank")
    assert constants.shape == (32, 3, 2, 12, 8, 8, 20)
    traces = compose(constants, suffix)
    np.testing.assert_array_equal(traces[..., 0, 3:6, :].reshape(32, 3, 2, 12, 2, 60),
                                  data["bit_input"][FIT:])
    stats, ranks, checks = {}, [], {}
    first = Forecast(ROOT / "weights" / f"paired-{SEEDS[0]}.npz")
    scale = first.std.astype(float)
    commands = first.net.commands.numpy().astype(float) * np.array([.30, .30, 1.2])
    np.testing.assert_allclose(commands[2], [.28, 0, -.75])
    physical = kinematics(h, commands, scale)
    y = target_values(suffix, data["fork_xy"][FIT:], scale)
    with np.load(ROOT / "results/paired_jepa.npz") as reference:
        for i, seed in enumerate(SEEDS):
            model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
            np.testing.assert_array_equal(model.std, scale)
            anchor, code_gap, xy = network(model, h, traces)
            np.testing.assert_allclose(xy, reference["paired_jepa"][i], atol=1e-4, rtol=0.)
            pred, latent, rank = forecast(feat, anchor, code_gap, gap(y))
            pred["turn"] = physical
            ranks.extend(dict(seed=seed, **r) for r in rank)
            for name in MODELS:
                metrics = errors(pred[name], y, xy[..., PREFIX, :], latent.get(name), code_gap)
                terms = audit(pred[name], suffix, data["fork_xy"][FIT:], scale, xy, metrics)
                for key, value in terms.items():
                    checks.setdefault((name, key), []).append(value)
                for key, value in metrics.items():
                    stats.setdefault((name, key), []).append(value)
    summarize(stats, ranks, y, out)
    save(out / "audit.csv", decompose(checks))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    from switch_replay import load_verified
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--suffix", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(*load_verified(a.prefix, a.suffix), a.out)
