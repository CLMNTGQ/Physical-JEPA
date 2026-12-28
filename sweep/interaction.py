"""Archived payload contrasts. Only the evaluator accesses paired worlds and true futures."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import FIT, ROOT, bank, bootstrap, save
from infer import Forecast
from readout import layout, representations, ridge, verified
from response import encode_model
from source_audit import inputs


def folds():
    for start in (0, 16):
        held = np.arange(start, start + 16)
        for k in range(1, 12):
            query = np.array([0, k, 24, 24+k])
            yield (held + 16) % 32, held, np.setdiff1d(np.arange(36), query), query


def effects(x):
    """[family, comparison, 2 loads, 2 surfaces, launch, action, XY in mm]."""
    d = x[:, :, :, 0, ..., 0] - x[:, :, :, 1, ..., 0]
    return d, d[:, :, 1] - d[:, :, 0]


def truth(xy):
    vals = layout(xy)
    keys = [[0, k, 24, 24+k] for k in range(1, 12)]
    return vals[:, keys].reshape(len(vals), 11, 2, 2, 2, 8, 2)


def collisions(h, gamma):
    if h.shape != (32, 3, 12, 3, 3, 2, 8, 20) or gamma.shape != (32, 11, 2, 8):
        raise ValueError("Invalid archive")
    curr = h[:, (0, 2)]
    same = np.all(curr[:, :, :1] == curr[:, :, 1:], axis=(1, 3, 4, 5, 7))
    power = (gamma ** 2).mean((2, 3))
    for tick in range(8):
        tied = same[..., :tick+1].all(2)
        missed = np.mean(power * tied)
        yield dict(cutoff_ms=(tick+1)*200, identical=tied.sum(), comparisons=tied.size,
                   rmse_floor_mm=np.sqrt(missed), power_fraction=missed / power.mean() if power.any() else 0.)


def readout(training_codes, labels, queries, projection=None):
    """One reader per fold and action. Never estimate moments on evaluation queries."""
    result = np.full((len(queries), 32, 11, 2, 2, 2, 8, 2), np.nan)

    def batch(x):
        return x.reshape(-1, 8, x.shape[-1]).swapaxes(0, 1)

    for fit, held, keep, cells in folds():
        train = np.ix_(fit, keep)
        test = np.ix_(held, cells)
        test_codes = np.concatenate([batch(q[test]) for q in queries], axis=1)
        p = ridge(batch(training_codes[train]), batch(labels[train]), test_codes, projection)
        result[:, held, cells[1]-1] = p.swapaxes(0, 1).reshape(len(queries), 16, 2, 2, 2, 8, 2)
    assert np.isfinite(result).all()
    return result


def frozen(seed, h):
    model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
    for edge in (None, 0, 2):
        x = h.copy()
        if edge is not None:
            x[:, :, :, :, edge] = model.mean
        codes = np.stack([encode_model(model, x[:, :, k]).reshape(32, 3, 8, 32)
                          for k in range(12)], axis=2)
        # One forecast per candidate, repeated across its two evaluation launches.
        yield np.repeat(codes.reshape(32, 36, 1, 8, 32), 2, axis=2)


def errors(p, t):
    d, g = effects(p - t)
    return {name: np.square(x).reshape(len(t), -1).mean(1)
            for name, x in (("effect", d), ("interaction", g), ("xy", p - t))}


def run(traces, out):
    torch.set_num_threads(1)
    xy = bank(ROOT / "bank")["xy"][FIT:].astype(float) * 1000
    target = truth(xy)
    _, gamma = effects(target)
    h = inputs()
    labels = layout(xy)
    groups, scores, family_rows, moments = {}, [], [], {}

    centred = {}
    per_fit = []
    response = gamma - gamma.mean(-1, keepdims=True)

    def record(name, seed, pred):
        if name.startswith("mask_"):
            np.testing.assert_allclose(effects(pred)[1], 0., rtol=0., atol=1e-10)
        g = effects(pred)[1]
        for pairing, aligned in (("same", g), ("other", g[:, :, ::-1])):
            def family(x):
                return x.reshape(len(g), -1).mean(1)
            err = family((aligned - aligned.mean(-1,keepdims=True) - response)**2)
            centred.setdefault((name,pairing),[]).append(err)
            per_fit.append(dict(model=name, pairing=pairing, seed=seed, rmse_mm=np.sqrt(err.mean())))
            cols = family(aligned**2), family(aligned*gamma), family((aligned-gamma)**2)
            np.testing.assert_allclose(cols[0] - 2*cols[1], cols[2] - family(gamma**2), atol=1e-10)
            moments.setdefault((name, pairing), []).append(cols)
        for metric, loss in errors(pred, target).items():
            groups.setdefault((name, metric), []).append(loss)
            scores.append(dict(model=name, seed=seed, metric=metric, rmse_mm=np.sqrt(loss.mean()),
                               first=np.sqrt(loss[:16].mean()), second=np.sqrt(loss[16:].mean())))

    for name, seed, x, proj in representations(traces):
        if name == "mean":
            offset = np.ones_like(labels[..., :1])
            record("zero", seed, readout(offset, labels, [offset])[0])
            continue
        z = layout(x)
        query = [z]
        methods = [name]
        if name == "teacher":
            query.extend(frozen(seed, h))
            methods.extend(("forecast", "mask_body", "mask_floor"))
        for method, pred in zip(methods, readout(z, labels, query, proj), strict=True):
            record(method, seed, pred)
        print(name, seed, flush=True)

    draws = bootstrap()
    contrast, summary = [], []
    for (name, metric), observations in groups.items():
        values = np.stack(observations)
        pooled = values.mean(0)
        for i, err in enumerate(pooled):
            family_rows.append(dict(model=name, metric=metric, family=320+i, mse_mm2=err))
        summary.append(dict(model=name, metric=metric, rmse_mm=np.sqrt(values.mean()),
                            first=np.sqrt(pooled[:16].mean()), second=np.sqrt(pooled[16:].mean())))
        refs = ["zero"] if name != "zero" else []
        if name == "teacher":
            refs += ["raw", "project"]
        if name == "forecast":
            refs += ["teacher", "mask_body", "mask_floor"]
        for ref in refs:
            delta = pooled - np.mean(groups[ref, metric], axis=0)
            lo, hi = np.quantile(draws @ delta, [.025, .975])
            contrast.append(dict(first=name, reference=ref, metric=metric, delta_mm2=delta.mean(),
                                 low=lo, high=hi, block_320=delta[:16].mean(), block_336=delta[16:].mean()))
    out.mkdir(exist_ok=True, parents=True)
    check = []
    for (name, pairing), items in moments.items():
        power, product, mse = np.mean(items, axis=0)
        if name in ("forecast", "mask_body", "mask_floor"):
            np.testing.assert_array_equal(items, moments[name, "same"])
        delta = power - 2*product
        lo, hi = np.quantile(draws @ delta, [.025, .975])
        check.append(dict(model=name, pairing=pairing, amplitude_mm=np.sqrt(power.mean()),
                          product_mm2=product.mean(), rmse_mm=np.sqrt(mse.mean()),
                          delta_mm2=delta.mean(), low=lo, high=hi))
    table, individual = [], []
    for (name, pairing), data in centred.items():
        mse = np.mean(data, axis=0)
        delta = mse - np.mean(centred["zero", pairing], axis=0)
        lo, hi = np.quantile(draws @ delta, [.025,.975])
        table.append(dict(model=name, pairing=pairing, rmse_mm=np.sqrt(mse.mean()),
                          delta_mm2=delta.mean(), low=lo, high=hi,
                          first_delta=delta[:16].mean(), second_delta=delta[16:].mean()))
        individual.extend(dict(model=name,pairing=pairing,family=320+i,mse_mm2=v)
                          for i,v in enumerate(mse))
    save(out / "centred.csv", table)
    save(out / "centred_scores.csv", per_fit)
    save(out / "centred_families.csv", individual)
    save(out / "launch_check.csv", check)
    save(out / "collisions.csv", collisions(h, gamma))
    save(out / "scores.csv", scores)
    save(out / "summary.csv", summary)
    save(out / "families.csv", family_rows)
    save(out / "contrasts.csv", contrast)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(verified(args.cache, None, 1), args.out)
