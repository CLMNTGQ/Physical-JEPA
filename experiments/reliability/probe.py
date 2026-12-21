"""Exploratory readouts of frozen states. Labels are exclusive to this diagnostic."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dynamics import EVAL, SEEDS, N, Panel, features, fixed
from identify import extrema
from scipy.stats import rankdata
from score_panel import TWIN, clean_split, noises, particles, restore, save, tensor

READOUT = 912260


def read(net, x, e):
    # The observer knows which path to inspect. Predictor receives no extra input.
    select = (x[:, :, [0, 2], -1] == 1.0).all(-1)
    assert torch.all(select.sum(1) == 1)
    h = net.edge(x)
    path = net.route(h.flatten(2))
    lp = net.scores(x)
    w = lp.softmax(1)
    pooled = w.transpose(1, 2) @ path
    total = torch.logsumexp(lp, 1)
    state = torch.cat((pooled, total[..., None]), -1)
    q = net.query.expand(len(x), -1)
    gen = net.read(torch.cat((state, q[..., None]), -1))
    mean, loading = gen[..., :2], gen[..., 2:].reshape(len(x), 8, 2, 4)
    rebuild = mean[:, None] + 0.25 * torch.einsum("naik,nsk->nsai", loading, e.flatten(2)[..., :4])
    torch.testing.assert_close(rebuild, net(x, e))
    # Exact terminal SD under the Gaussian draw and linear ridge decoder.
    decoder = torch.as_tensor(fixed()["dec"][:, -1], dtype=torch.float64)
    factors = loading.double().flatten(1, 2).transpose(1, 2) @ decoder
    exact = 0.25 * torch.linalg.vector_norm(factors, dim=1, keepdim=True)
    return {
        key: v.double().numpy()
        for key, v in {
            "negative_exact_sd": -exact,
            "middle_sensors": x[select][:, 1, :32],
            "middle_memory": h[select][:, 1],
            "path_memory": path[select],
            "pooled_memory": state[:, -1],
            "path_weight": w[select][:, -1:],
            "path_precision": lp[select][:, -1:],
            "all_commands": x[..., 32:].flatten(1),
            "unchanged_paths": x[~select].reshape(len(x), 2, -1).flatten(1),
        }.items()
    }


def probe(x, y):
    # The penalty is fixed in standardized coordinates. No model selection.
    mu, sd = x.mean(0), x.std(0).clip(1e-5)
    z = (x - mu) / sd
    beta = np.linalg.solve(
        z.T @ z / len(x) + 0.001 * np.eye(z.shape[1]), z.T @ (y - y.mean()) / len(x)
    )
    return lambda v: ((v - mu) / sd) @ beta + y.mean()


def auc(y, v):
    n, m = y.sum(), (~y).sum()
    return (rankdata(v)[y].sum() - n * (n + 1) / 2) / (n * m)


@torch.no_grad()
def run(cache, out):
    torch.set_num_threads(1)
    ref = Panel(N, READOUT)
    f = Panel(N, EVAL)
    train = tensor(features(ref.history("intermediate")))
    x = [tensor(features(f.history(key))) for key in TWIN]
    y = extrema(ref.history("intermediate", False))[0][:, -1] < 1e-7
    labels = clean_split(f)
    mismatch = labels[0] ^ labels[1]
    result = []
    for name in ("reliability", "command_gate"):
        for seed in SEEDS:
            net = restore(name, seed, cache)
            draws = noises(seed)[1]
            e = draws[:, :2]
            reference = read(net, train, e)
            obs = [read(net, v, e) for v in x]
            for rec, inp in zip(obs, x, strict=True):
                raw, _ = particles(net, name, inp, draws)
                rec["negative_sample_sd"] = -raw[:, :, -1, -1].std(1, ddof=1, keepdims=True)
            reference["negative_sample_sd"] = None
            for stage, values in reference.items():
                if stage.startswith("negative_"):
                    a, b = (item[stage][:, 0] for item in obs)
                else:
                    predict = probe(values, y)
                    a, b = (predict(item[stage]) for item in obs)
                # Same pair, different observability, never two independent units.
                margin = np.where(labels[0], a - b, b - a)[mismatch]
                if stage in ("all_commands", "unchanged_paths"):
                    assert np.array_equal(a, b)
                result.append(
                    {
                        "model": name,
                        "seed": seed,
                        "stage": stage,
                        "n": N,
                        "n_discordant": mismatch.sum(),
                        "dimension": obs[0][stage].shape[1],
                        "single_auc": auc(labels[0], a),
                        "paired_rank": (np.sign(margin).mean() + 1) / 2,
                    }
                )
    table = pd.DataFrame(result)
    save(out, "probe_fits", table)
    means = (
        table.drop(columns="seed").groupby(["model", "stage"], sort=False, as_index=False).mean()
    )
    save(out, "probes", means)
    print(means.to_string(index=False))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.cache, a.out)
