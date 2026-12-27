"""Matched forecasts of the floor effect and its change across payloads."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from common import FIT, LOADS, ROOT, bank, bootstrap, save
from infer import Forecast
from response import PENALTY, center, diff, features, fit_kernel, folds
from source_audit import inputs
from switch_forecast import KEEP, compose, fit_rule, gap, network, target_values
from switch_replay import load_verified
from switch_scale import inner_splits, moments, multiplier
from teacher_replay import SEEDS

RULES = ("zero", "floor", "direct", "anchor", "repeat", "no_anchor")
METRICS = ("floor_effect", "load_difference")


def floor_rule(x, y):
    """Only the empty body's floor measurements enter the floor-only kernel."""
    _, gram, apply = fit_kernel((x[0], np.zeros_like(x[1])))
    n = len(gram)
    labels = center(y).mean(3).reshape(n, -1)
    w = np.linalg.solve(gram + PENALTY * np.eye(n), labels)
    offset = y.mean((0, 1, 2, 3))

    def predict(query):
        _, k = apply((query[0], np.zeros_like(query[1])))
        return offset + (k @ w).reshape(*query[0].shape[:3], *offset.shape)
    return predict


def floor_alpha(x, y):
    total = np.zeros(2)
    for fit, val in inner_splits():
        rule = floor_rule(tuple(a[fit] for a in x), y[fit])
        c, p, _ = moments(rule(tuple(a[val] for a in x)), y[val])
        total += [c.mean(), p.mean()]
    return multiplier(*total)


def old_alphas():
    totals = {}
    with (ROOT / "switch_scale/inner.csv").open() as f:
        for r in csv.DictReader(f):
            key = int(r["seed"]), int(r["block"]), float(r["held_g"]), r["model"]
            parts = totals.setdefault(key, {})
            assert int(r["inner"]) not in parts
            parts[int(r["inner"])] = (float(r["cross"]), float(r["power"]))
    assert len(totals) == 240 and all(set(t) == set(range(4)) for t in totals.values())
    return {k: multiplier(*np.sum(list(t.values()), axis=0)) for k, t in totals.items()}


def load_difference(x, held):
    return x[:, [held]] - np.delete(x, held, axis=1)


def family_mean(x):
    return x.reshape(len(x), -1).mean(1)


def score(p, y, held):
    """Only this evaluator compares predictions from different source libraries."""
    error = diff(p[:, :, :, None] - y)[..., ~KEEP, 20:40]
    return np.stack((family_mean(error[:, held]**2), family_mean(load_difference(error, held)**2)))


def diagnostics(y, held):
    d = load_difference(diff(y)[..., ~KEEP, 20:40], held)
    return family_mean(d[:, :, :, 0] * d[:, :, :, 1])


def summarize(losses, cross, out):
    weights = bootstrap()
    values = losses.mean(axis=(0, 3))  # rule, metric, family
    assert values.shape == (len(RULES), 2, 32) and np.isfinite(values).all()
    np.testing.assert_allclose(values[0, 1], values[1, 1], atol=1e-12, rtol=0)
    with (ROOT / "switch_scale/scores.csv").open() as f:
        history = {(r["model"], int(r["seed"])): [float(r[c]) for c in ("rmse", "block_320", "block_336")]
                   for r in csv.DictReader(f) if r["metric"] == "sensor_80"}
    summary, contrasts, rows = [], [], []
    for i, method in enumerate(RULES):
        for j, metric in enumerate(METRICS):
            v = losses[:, i, j].mean(1)
            rmses = np.sqrt(np.stack([v.mean(1), v[:, :16].mean(1), v[:, 16:].mean(1)], axis=1))
            for k, seed in enumerate(SEEDS):
                if j == 0 and method != "floor":
                    np.testing.assert_allclose(rmses[k], history[method, seed], atol=1e-8, rtol=0)
                for f, err in enumerate(v[k]):
                    rows.append(dict(rule=method, metric=metric, seed=seed, family=f+320, mse=err))
            pooled, first, second = rmses.mean(0)
            summary.append(dict(rule=method, metric=metric, rmse=pooled, first=first, second=second))
    for method, ref in [("floor", "zero"), ("direct", "floor"), ("anchor", "floor"),
                        ("repeat", "floor"), ("repeat", "direct"), ("repeat", "no_anchor")]:
        for j, metric in enumerate(METRICS):
            delta = values[RULES.index(method), j] - values[RULES.index(ref), j]
            lo, hi = np.quantile(weights @ delta, [.025, .975])
            contrasts.append(dict(rule=method, reference=ref, metric=metric, delta=delta.mean(),
                                  low=lo, high=hi, first=delta[:16].mean(), second=delta[16:].mean()))
    repeat = cross.mean((0, 1))
    lo, hi = np.quantile(weights @ repeat, [.025, .975])
    out.mkdir(exist_ok=True, parents=True)
    save(out / "scores.csv", summary)
    save(out / "contrasts.csv", contrasts)
    save(out / "families.csv", rows)
    save(out / "launches.csv", [dict(product=repeat.mean(), low=lo, high=hi,
                                     first=repeat[:16].mean(), second=repeat[16:].mean())])


def run(constants, suffix, out):
    torch.set_num_threads(1)
    h = inputs()
    x = features(h)
    traces = compose(constants, suffix)
    xy = bank(ROOT / "bank")["fork_xy"][FIT:]
    alphas, multipliers = old_alphas(), []
    errors = np.full((len(SEEDS), len(RULES), 2, 3, 32), np.nan)
    products = np.full((len(SEEDS), 3, 32), np.nan)
    for k, seed in enumerate(SEEDS):
        model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
        y = gap(target_values(suffix, xy, model.std.astype(float)))
        anchor, code, _ = network(model, h, traces)
        for train, test in folds():
            idx, held = test[0].ravel(), test[1].item()
            block = 320 + int(idx[0])
            fit, query = tuple(a[train] for a in x), tuple(a[idx] for a in x)
            joint, _ = fit_rule(fit, anchor[train], code[train], y[train])
            raw, _ = joint(query, anchor[idx])
            raw["floor"] = floor_rule(fit, y[train])(query)
            floor_a = floor_alpha(fit, y[train])
            offset = y[train].mean(axis=(0, 1, 2, 3))
            products[k, held, idx] = diagnostics(y[idx], held)
            for i, name in enumerate(RULES):
                alpha = floor_a if name == "floor" else alphas[seed, block, LOADS[held], name]
                pred = offset + alpha * (raw[name] - offset)
                if name == "floor":
                    np.testing.assert_allclose(load_difference(pred, held), 0., atol=1e-10)
                errors[k, i, :, held][:, idx] = score(pred, y[idx], held)
                multipliers.append(dict(seed=seed, block=block, held_g=LOADS[held], rule=name, alpha=alpha))
        print("Verified", seed, flush=True)
    summarize(errors, products, out)
    save(out / "multipliers.csv", multipliers)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", type=Path, required=True)
    cli.add_argument("--suffix", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(*load_verified(args.prefix, args.suffix), args.out)
