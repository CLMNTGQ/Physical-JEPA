"""Small, source-only corrections to a frozen JEPA. See research/response-design.md."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import FIT, ROOT, bank, bootstrap, save
from infer import Forecast
from readout import verified
from source_audit import inputs
from teacher_replay import SEEDS

RANK = 8
PENALTY = .05
ADAPTERS = ("full", "variance", "repeat", "additive", "shifted")


def folds():
    for start in (0, 16):
        held = np.arange(start, start + 16)
        for load in range(3):
            yield np.ix_((held + 16) % 32, np.delete(np.arange(3), load)), np.ix_(held, [load])


def features(histories):
    """Preserve the leading axes, including tiles. No other observations are used."""
    if histories.shape[-5:] != (3, 3, 2, 8, 20):
        raise ValueError("Invalid history axes")
    return tuple(histories[..., :, edge, 1, :, :].astype(float).reshape(
        *histories.shape[:-5], 480) for edge in (2, 0))


def center(x):
    return x - x.mean(axis=2, keepdims=True)


def fit_kernel(train):
    """The fitted mean and scales apply to a single candidate at deployment."""
    blocks, transforms = [], []
    for i, x in enumerate(train):
        mu = x.mean(axis=(0, 1, 2))
        sd = x.std(axis=(0, 1, 2))
        sd[sd == 0] = 1.
        scale = np.sqrt(x.shape[-1]) * sd
        transforms.append((mu, scale))
        z = (x - mu) / scale
        if i == 1:
            assert np.all(x == x[:, :, :1])
        blocks.append((center(z) if i == 0 else z).reshape(-1, x.shape[-1]))
    floor, body = blocks
    gram = floor @ floor.T
    both = gram * (1. + body @ body.T)

    def evaluate(query):
        rows = [((q - mu) / scale).reshape(-1, len(mu))
                for q, (mu, scale) in zip(query, transforms, strict=True)]
        additive = rows[0] @ floor.T
        return additive * (1. + rows[1] @ body.T), additive

    return both, gram, evaluate


def spectral(x, cross):
    """x has shape [training examples, 2 starts, latent width]."""
    a, b = x[:, 0], x[:, 1]
    m = (a.T @ b + b.T @ a) if cross else (a.T @ a + b.T @ b)
    eig, vec = np.linalg.eigh(m / (2 * len(x)))
    basis = vec[:, -RANK:][:, eig[-RANK:] > 0]
    return basis @ basis.T, basis.shape[1]


def fit_adapter(train, errors):
    """No endpoint or evaluation-future argument. errors are fit-only teacher minus forecast."""
    both, gram, apply = fit_kernel(train)
    centered = center(errors).reshape(-1, 2, 256)
    average = centered.mean(1)
    repeat, rank = spectral(centered, True)
    var, _ = spectral(centered, False)
    residual = np.roll(average.reshape(-1, 12, 256), 1, axis=1).reshape(-1, 256)
    # A joint circular shift of the two targets leaves both second moments unchanged.
    eye = PENALTY * np.eye(len(gram))
    full_w, shift_w = np.split(np.linalg.solve(both + eye, np.c_[average, residual]), 2, axis=1)
    additive_w = np.linalg.solve(gram + eye, average)

    def forecast(query):
        joint, additive = apply(query)
        raw = joint @ full_w
        return dict(full=raw, variance=raw @ var, repeat=raw @ repeat,
                    additive=additive @ additive_w @ repeat, shifted=joint @ shift_w @ repeat)

    return forecast, rank


def supervised(train, query, xy):
    """An independent, endpoint-supervised difference comparator. No ordinary XY estimate."""
    kernel, _, apply = fit_kernel(train)
    y = center(xy).mean(axis=3).reshape(-1, 16)
    return apply(query)[0] @ np.linalg.solve(kernel + PENALTY * np.eye(len(y)), y)


@torch.no_grad()
def encode_model(model, h):
    # Reproduce the original per-tile inference batch exactly. No evaluator inputs.
    x = ((h - model.mean) / model.std).reshape(-1, 3, 3, 320)
    arr = np.concatenate([x, np.broadcast_to(model.source_commands, (*x.shape[:-1], 6))], -1)
    return model.net(torch.from_numpy(arr))[0].numpy().astype(float)


def decode(model, z):
    xy = np.einsum("...aj,ajk->...ak", z, model.reader) + model.offset
    return (model.center + xy.astype("f") * model.scale).astype(float) * 1000.


def run_folds(feat, frozen, teacher):
    updated = {key: np.full_like(frozen, np.nan) for key in ADAPTERS}
    ranks = []
    for fit, test in folds():
        apply, rank = fit_adapter(tuple(u[fit] for u in feat),
                                  teacher[fit] - np.expand_dims(frozen[fit], 3))
        ranks.append(rank)
        # One forecast per independent candidate. No centering across queries.
        corrections = apply(tuple(u[test] for u in feat))
        for key, d in corrections.items():
            updated[key][test] = frozen[test] + d.reshape(frozen[test].shape)
    assert all(np.isfinite(v).all() for v in updated.values())
    return updated, ranks


def diff(x):
    return x[:, :, :1] - x


def family(x):
    return np.mean(np.square(x).reshape(len(x), -1), axis=1)


def scores(xy, y, z=None, teacher=None, ordinary=True):
    # Observations [family, load, tile, reset, action, coordinate]. Predictions omit reset.
    err = np.expand_dims(xy, 3) - y
    de = diff(err)[..., 0]
    # Average squared difference over the 28 unordered command pairs.
    rows = dict(effect_mm=family(de),
                actions_mm=16 / 7 * family(de - de.mean(-1, keepdims=True)))
    if ordinary:
        rows["xy_mm"] = .5 * (family(err) + family(err[:, :, :1]))
    if teacher is not None:
        rows["latent"] = family(diff(np.expand_dims(z, 3) - teacher))
    return rows


def experiment(h, traces, y, out):
    torch.set_num_threads(1)
    feat = features(h)
    pred = np.full((32, 3, 12, 8, 2), np.nan)
    for fit, test in folds():
        result = supervised(tuple(u[fit] for u in feat), tuple(u[test] for u in feat), y[fit])
        pred[test] = result.reshape(pred[test].shape)
    assert np.isfinite(pred).all()
    errors, table, rank_rows = {}, [], []

    def record(name, seed, metrics):
        for metric, mse in metrics.items():
            assert mse.shape == (32,) and np.isfinite(mse).all()
            errors.setdefault((name, metric), []).append(mse)
            table.append(dict(model=name, seed=seed, metric=metric, rmse=np.sqrt(mse.mean()),
                              block_320=np.sqrt(mse[:16].mean()), block_336=np.sqrt(mse[16:].mean())))

    record("supervised", "", scores(pred, y, ordinary=False))
    with np.load(ROOT / "results/direct_xy.npz") as direct, np.load(
            ROOT / "results/paired_jepa.npz") as original:
        for i, seed in enumerate(SEEDS):
            model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
            frozen = np.stack([encode_model(model, h[:, :, k]).reshape(32, 3, 8, 32)
                               for k in range(12)], axis=2)
            xy = decode(model, frozen)
            np.testing.assert_allclose(xy, original["paired_jepa"][i], atol=1e-4, rtol=0.)
            # Fixed EMA applied independently. Only fitting slices enter the adapter.
            x = ((traces - model.mean) / model.std).reshape(-1, 8, 160)
            with torch.no_grad():
                teacher = model.net.teacher(torch.from_numpy(x)).numpy().astype(float)
            teacher = teacher.reshape(32, 3, 2, 12, 8, 32).swapaxes(2, 3)
            record("zero", seed, scores(0 * xy, y, 0 * frozen, teacher, False))
            record("direct_xy", seed, scores(direct["direct_xy"][i], y))
            record("frozen", seed, scores(xy, y, frozen, teacher))
            updated, ranks = run_folds(feat, frozen, teacher)
            rank_rows.extend(dict(seed=seed, block_start=320 + 16 * (j // 3),
                                  held_load_index=j % 3, rank=r) for j, r in enumerate(ranks))
            for key, z in updated.items():
                record(key, seed, scores(decode(model, z), y, z, teacher))
    out.mkdir(exist_ok=True, parents=True)
    save(out / "scores.csv", table)
    save(out / "ranks.csv", rank_rows)
    contrasts = []
    for (name, metric), values in errors.items():
        if name == "repeat":
            continue
        d = np.mean(errors["repeat", metric], axis=0) - np.mean(values, axis=0)
        low, high = np.quantile(bootstrap() @ d, [.025, .975])
        contrasts.append(dict(reference=name, metric=metric, repeat_minus_reference_mse=d.mean(),
                              low=low, high=high, block_320=d[:16].mean(), block_336=d[16:].mean()))
    save(out / "contrasts.csv", contrasts)
    summary = []
    for (name, metric), values in errors.items():
        vals = np.stack(values)
        summary.append(dict(model=name, metric=metric, mean_rmse=np.sqrt(vals.mean(1)).mean(),
                            block_320=np.sqrt(vals[:, :16].mean(1)).mean(),
                            block_336=np.sqrt(vals[:, 16:].mean(1)).mean()))
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cache", type=Path)
    group.add_argument("--assets", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frames = verified(args.cache, args.assets, args.jobs)
    positions = bank(ROOT / "bank")["xy"][FIT:].astype(float).swapaxes(2, 3) * 1000.
    experiment(inputs(), frames, positions, args.out)
