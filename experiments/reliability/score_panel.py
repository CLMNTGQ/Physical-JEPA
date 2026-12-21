"""Measure physical forecasts and calibration on paired development histories."""

import hashlib
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dynamics import (
    BOOT,
    CAL,
    EVAL,
    MM,
    PANELS,
    SEEDS,
    N,
    Panel,
    decode,
    embed,
    features,
    fixed,
)
from fit import METHODS, model
from scipy.spatial.distance import cdist

# isort: split
from evidence_net import tensor
from identify import extrema
from learn import S
from mechanical import estimate

TWIN = PANELS[:2]
SWAP = "exchanged"
POINT = "mechanical"
SPLIT = ("ambiguous", "resolved")


def contrast(z):
    return (z[..., 1:, :] - z[..., :1, :]).reshape(*z.shape[:-2], 14) / np.sqrt(14.0)


def energy(z, y):
    a = contrast(z)
    n = a.shape[1]
    truth = np.linalg.norm(a - contrast(y)[:, None], axis=-1).mean(1)
    if n == 1:
        return truth
    # Off-diagonal estimate. No pairing across different families.
    return truth - 0.5 * np.array([cdist(row, row).sum() for row in a]) / (n * (n - 1))


def base_metrics(raw, lat, target):
    y = embed(target)
    mse = np.square(MM * (raw.mean(1) - target)).mean(-1)
    return dict(
        raw=mse.mean(1),
        latent=np.square(lat.mean(1) - y).mean((1, 2)),
        energy=energy(lat, y),
        **{f"a{i}": v for i, v in enumerate(mse.T)},
    )


def terminal(raw, target):
    v = MM * raw[:, :, -1, -1]
    error = np.abs(v.mean(1) - MM * target[:, -1, -1])
    sd = np.maximum(1e-5, v.std(1, ddof=1))
    return error, sd


def cutoff(raw, target):
    err, sd = terminal(raw, target)
    rank = math.ceil(0.90 * (len(err) + 1))
    return np.sort(err / sd)[rank - 1]


def intervals(raw, target, q):
    err, sd = terminal(raw, target)
    return {
        "width": 2 * q * sd,
        "coverage": (err <= q * sd).astype(float),
        "scale": np.full(len(err), q),
    }


def restore(name, seed, cache):
    net = model(name)
    state = torch.load(cache / f"{name}-{seed}.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


def noises(seed):
    return torch.randn(2, N, S, 3, 3, 2, generator=torch.Generator().manual_seed(seed + 700))


@torch.no_grad()
def particles(net, name, x, eps, other=None):
    rows = []
    for j in range(0, len(x), 64):
        block = slice(j, j + 64)
        arg = {} if other is None else {"exchange": other[block]}
        rows.append(net(x[block], eps[block], **arg))
    v = torch.cat(rows).numpy().astype(float)
    if name == "pooled_raw":
        raw = v * fixed()["scale"] + fixed()["mu"]
        return raw, embed(raw)
    return decode(v), v


def clean_split(f):
    labels = []
    for key in TWIN:
        width, _, _, span = extrema(f.history(key, False))
        true = f.s * f.gap()
        assert np.all((span[:, 0] <= true + 1e-8) & (span[:, 1] >= true - 1e-8))
        labels.append(width[:, -1] < 1e-7)
    return np.stack(labels)


def grouped(scores, labels):
    mismatch = labels[0] ^ labels[1]
    d = dict(scores)
    d["paired"] = {}
    for key in SPLIT:
        d[key] = {}
    for field in scores[TWIN[0]]:
        vals = np.stack([scores[name][field] for name in TWIN])
        d["paired"][field] = vals.mean(0)
        for flag, key in enumerate(SPLIT):
            d[key][field] = np.where(labels[0] == flag, vals[0], vals[1])[mismatch]
    return d


@torch.no_grad()
def neural(net, name, seed, cal, obs, ycal, yobs, exchange=False):
    a, b = noises(seed)
    scores = {}
    keys = TWIN if exchange else PANELS
    for i, layout in enumerate(keys):
        # Both views have the same marginal law. Use a single calibration
        # quantile from the original view, also for the reflected view.
        if layout != "mirror":
            r, _ = particles(net, name, cal[layout], a, cal["mirror"] if exchange else None)
            q = cutoff(r, ycal)
            del r
        other = obs[TWIN[1 - i]] if exchange else None
        raw, z = particles(net, name, obs[layout], b, other)
        v = base_metrics(raw, z, yobs)
        v.update(intervals(raw, yobs, q))
        if name in METHODS[:3]:
            inp = obs[layout] if other is None else other
            # A is the path with two high outer commands. Its slot is shuffled.
            index = (inp[:, :, [0, 2], -1] == 1.0).all(-1)
            assert torch.all(index.sum(1) == 1)
            v["weight_A"] = net.scores(inp).softmax(1)[index][:, -1].double().numpy()
        scores[layout] = v
        del raw, z
    return scores


def crossed(mat):
    """Resample whole fits and paired families separately. Rows are fits."""
    assert mat.ndim == 2
    m, n = mat.shape
    rng = np.random.default_rng(BOOT)
    draws = []
    for _ in range(50):
        fits = rng.integers(m, size=(100, m))
        families = rng.integers(n, size=(100, n))
        draws.append(np.take_along_axis(mat[fits].mean(1), families, axis=1).mean(1))
    return np.quantile(np.concatenate(draws), [0.025, 0.975])


def comparisons(stats):
    # Positive difference favors the candidate. Keep both sources of variation.
    rows = []

    def add(contrast, metric, ref, x, y):
        delta = x - y
        lo, hi = crossed(delta)
        rows.append(
            {
                "contrast": contrast,
                "metric": metric,
                "reference": ref,
                "baseline": x.mean(),
                "candidate": y.mean(),
                "gain": delta.mean(),
                "relative_gain": delta.mean() / x.mean(),
                "lower": lo,
                "upper": hi,
                "positive_fits": (delta.mean(1) > 0).sum(),
                "n": delta.shape[1],
            }
        )

    for name in (*METHODS[1:], SWAP, POINT):
        for metric in ("energy", "raw", "latent", "a7"):
            x = stats[name, "paired", metric]
            y = stats["reliability", "paired", metric]
            add("paired", metric, name, x, y)
    for name in (*METHODS, SWAP, POINT):
        for metric in ("a7", "raw", "energy", "width", "coverage"):
            if (name, "ambiguous", metric) in stats:
                add(
                    "within_pair",
                    metric,
                    name,
                    stats[name, "ambiguous", metric],
                    stats[name, "resolved", metric],
                )
    return pd.DataFrame(rows)


def save(out, name, table):
    pd.DataFrame(table).to_csv(out / (name + ".csv"), index=False, float_format="%.11g")


@torch.no_grad()
def run(cache, out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    f, c = Panel(N, EVAL), Panel(N, CAL)
    cal = {key: tensor(features(c.history(key))) for key in PANELS}
    obs = {key: tensor(features(f.history(key))) for key in PANELS}
    for key in PANELS:
        for inputs, bank in ((obs, f), (cal, c)):
            x = tensor(features(bank.history(key, offset=False)))
            torch.testing.assert_close(x, inputs[key], rtol=0.0, atol=1e-7)
    assert torch.equal(obs[TWIN[0]][..., 32:], obs[TWIN[1]][..., 32:])
    labels = clean_split(f)
    print("Discordant pairs", int((labels[0] ^ labels[1]).sum()), flush=True)
    y, ycal = f.targets(), c.targets()
    stats, rows, weights = {}, [], []

    def collect(name, seed, scores):
        for panel, block in grouped(scores, labels).items():
            for field, values in block.items():
                assert np.isfinite(values).all()
                stats.setdefault((name, panel, field), []).append(values)
            rows.append(
                dict(
                    model=name,
                    seed=seed,
                    panel=panel,
                    n=len(block["raw"]),
                    **{k: v.mean() for k, v in block.items()},
                )
            )

    for name in METHODS:
        for seed in SEEDS:
            net = restore(name, seed, cache)
            path = cache / f"{name}-{seed}.pt"
            weights.append(
                {
                    "model": name,
                    "seed": seed,
                    "parameters": sum(p.numel() for p in net.parameters()),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
            collect(name, seed, neural(net, name, seed, cal, obs, ycal, y))
            if name == "reliability":
                collect(SWAP, seed, neural(net, name, seed, cal, obs, ycal, y, True))
        print("Scored", name, flush=True)
    scores = {}
    for key in PANELS:
        v = estimate(f.history(key))[:, None]
        scores[key] = base_metrics(v, embed(v), y)
    collect(POINT, 0, scores)
    stats = {k: np.stack(v) for k, v in stats.items()}
    tab = pd.DataFrame(rows)
    means = (
        tab.drop(columns="seed").groupby(["model", "panel", "n"], as_index=False, sort=False).mean()
    )
    save(out, "scores", means)
    save(out, "fits", tab)
    save(out, "weights", weights)
    save(out, "effects", comparisons(stats))
    print(
        means[means.panel.isin(["paired", *SPLIT])][
            ["model", "panel", "n", "energy", "raw", "a7", "coverage", "width", "weight_A"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.cache, a.out)
