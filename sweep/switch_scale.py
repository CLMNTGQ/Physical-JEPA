"""Nested, development-only calibration of pre-existing switch rules. No neural updates."""
import argparse
from pathlib import Path

import numpy as np
import torch

from audit_switch import audit, decompose
from common import FIT, LOADS, ROOT, bank, save
from infer import Forecast
from response import diff, features, folds
from source_audit import inputs
from switch_forecast import (KEEP, MODELS, PREFIX, compose, errors, fit_rule, gap,
                             kinematics, network, summarize, target_values)
from switch_replay import load_verified
from teacher_replay import SEEDS


def inner_splits():
    """Indices local to the already separated 16 training families and two loads."""
    for start in (0, 8):
        val = np.arange(start, start + 8)
        for load in (0, 1):
            yield np.ix_((val + 8) % 16, [1-load]), np.ix_(val, [load])


def moments(p, y):
    """Given gaps in one world, compare A with every tile. Use only tick 80."""
    predicted = diff(p)[..., ~KEEP, 20:40]
    observed = diff(y)[..., ~KEEP, 20:40]
    avg_target = observed.mean(3)
    return ((predicted * avg_target).mean(axis=(1, 2, 3, 4)),
            (predicted ** 2).mean(axis=(1, 2, 3, 4)),
            (observed ** 2).mean(axis=(1, 2, 3, 4, 5)))


def multiplier(cross, power):
    return float(np.clip(cross / power, 0., 1.)) if power > 0 else 0.


def calibrate(feat, anchor, code, y, turn, seed):
    pred = {name: np.full_like(turn, np.nan) for name in MODELS}
    ranks, factors, checks = [], [], []
    for i, (train, test) in enumerate(folds()):
        family, load = train[0].ravel(), train[1].ravel()
        info = dict(seed=seed, block=320 + 16*(i//3), held_g=LOADS[i%3])
        totals = {name: np.zeros(2) for name in MODELS}
        for j, (inner, val) in enumerate(inner_splits()):
            fit = np.ix_(family[inner[0].ravel()], load[inner[1].ravel()])
            score = np.ix_(family[val[0].ravel()], load[val[1].ravel()])
            rule, _ = fit_rule(tuple(v[fit] for v in feat), anchor[fit], code[fit], y[fit])
            raw, _ = rule(tuple(v[score] for v in feat), anchor[score])
            raw["turn"] = turn[score]
            for name in MODELS:
                cross, power, _ = moments(raw[name], y[score])
                totals[name] += [cross.mean(), power.mean()]
                factors.append(dict(**info, model=name, inner=j,
                                    fit_first=int(fit[0][0, 0])+320, fit_g=LOADS[fit[1].item()],
                                    val_first=int(score[0][0, 0])+320, val_g=LOADS[score[1].item()],
                                    cross=cross.mean(), power=power.mean()))
        rule, rank = fit_rule(tuple(v[train] for v in feat), anchor[train], code[train], y[train])
        outer, _ = rule(tuple(v[test] for v in feat), anchor[test])
        outer["turn"] = turn[test]
        for (base, j), (r, v) in rank.items():
            ranks.append(dict(**info, prefix=PREFIX[j], base=base, repeat_rank=r, variance_rank=v))
        offset = y[train].mean(axis=(0, 1, 2, 3))
        for name in MODELS:
            alpha = multiplier(*totals[name])
            pred[name][test] = offset + alpha*(outer[name] - offset)
            # Output-only evaluation terms. Nothing below feeds the multiplier.
            cross, power, truth = moments(outer[name], y[test])
            for f, c, p, t in zip(test[0].ravel(), cross, power, truth, strict=True):
                checks.append(dict(**info, model=name, family=320+f, alpha=alpha,
                                   cross=c, power=p, truth=t))
    return pred, ranks, factors, checks


def run(constants, suffix, out):
    torch.set_num_threads(1)
    h = inputs()
    feat = features(h)
    traces = compose(constants, suffix)
    raw = bank(ROOT / "bank")["fork_xy"][FIT:]
    stats, counts, factors, checks, audits = {}, [], [], [], {}
    for seed in SEEDS:
        model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
        scale = model.std.astype(float)
        cmd = model.net.commands.numpy().astype(float) * np.array([.30, .30, 1.2])
        turn = kinematics(h, cmd, scale)
        y = target_values(suffix, raw, scale)
        anchor, code, xy = network(model, h, traces)
        pred, rank, folds_used, diagnostic = calibrate(feat, anchor, code, gap(y), turn, seed)
        counts.extend(rank)
        factors.extend(folds_used)
        checks.extend(diagnostic)
        for name in MODELS:
            result = errors(pred[name], y, xy[..., PREFIX, :])
            for key, value in audit(pred[name], suffix, raw, scale, xy, result).items():
                audits.setdefault((name, key), []).append(value)
            for key, value in result.items():
                stats.setdefault((name, key), []).append(value)
    summarize(stats, counts, y, out)
    save(out / "inner.csv", factors)
    save(out / "outer.csv", checks)
    save(out / "audit.csv", decompose(audits))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--suffix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(*load_verified(args.prefix, args.suffix), args.out)
