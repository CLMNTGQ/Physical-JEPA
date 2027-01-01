"""Verify every forecast before scoring clean held vectors. No selection."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from panel import BASES, HELD, JOBS, NOISE, POPS, QUERY, ROOT, SEEDS, inputs, key, response
from freeze import ARMS, digest, frozen
from bridge import DOUBLE, SINGLE

TOL = 1e-9
COLS = ("worst", "block_1", "block_2", "support", "rare", "lost", "forced")
ALL = ARMS+("unpacked",)
MAIN = [(layout, "independent", axis, "new") for layout, axis in product(HELD, BASES)]


def verify(cache):
    raw = (ROOT/"forecasts.json").read_bytes()
    sealed = json.loads(raw)
    if ((cache/"forecasts.json").read_bytes() != raw or frozen() != sealed["files"]
            or list(ARMS) != sealed["arms"] or set(sealed["records"]) != set(map(key, JOBS))):
        raise ValueError("unexpected forecast manifest")
    checked = {}
    for job in JOBS:
        with np.load(cache/(key(job)+".npz"), allow_pickle=False) as z:
            p = dict(z)
        if digest(p) != sealed["records"][key(job)]:
            raise ValueError("changed forecast "+key(job))
        checked[job] = p
    return sha256(raw).hexdigest(), checked


def errors(pred, y, code, edges):
    """Output one vector per method. Input rows index commands, pairs, channels."""
    t = DOUBLE @ y.reshape(2, 2, 16, 8)
    d = DOUBLE @ pred.reshape(-1, 2, 2, 16, 8)
    block = np.linalg.norm(d-t, axis=-1).max(axis=(1, 3))
    signed = SINGLE @ (pred-y).reshape(-1, 2, 2, 16, 8)
    rmse = np.sqrt((signed**2).sum(-1).mean((1, 2, 3)))
    z = t[..., -1]
    rare = abs(z) > 1
    if not np.all(rare.sum(-1) == 9):
        raise ValueError("incorrect rare event mask")
    delta = abs(d[..., -1][:, rare]-z[rare]).max(1)
    lost = (d[..., -1][:, rare]/z[rare] < .5).mean(1)
    if code is None:
        forced = np.zeros(len(pred))
    else:
        i, j = edges.T
        cell = code[:, 0, i]*8+code[:, 1, j]
        vectors = np.eye(64)[cell].reshape(-1, 2, 16, 64)
        zero = (DOUBLE @ vectors == 0).all(-1)
        if (abs(d)*zero[:, None, :, :, None]).max() > 1e-9:
            raise ValueError("a prediction uses hidden information")
        forced = zero[:, rare[0]].mean(1)
    return np.column_stack((block.max(1), block, rmse, delta, lost, forced))


def score(data):
    if set(data) != set(JOBS):
        raise ValueError("incomplete panel union")
    results, paths = {}, {}
    for job, p in data.items():
        seed = job[0]
        for pop, offset in enumerate((0, 9000)):
            y = response(seed, inputs(seed+offset), p["edges"], QUERY)
            a = errors(p["pred"][:, pop], y, p["codes"][:, :, pop], p["edges"])
            b = errors(p["unpacked"][None, pop], y, None, p["edges"])
            j = (*job, POPS[pop])
            results[j] = np.concatenate((a, b))
            if j[1:] in MAIN:
                paths[j] = errors(p["path_pred"][:, pop], y, p["path_codes"][:, :, pop], p["edges"])
    return results, paths


def pooled(v):
    mean = v.mean(axis=0)
    mean[..., 3] = np.sqrt((v[..., 3]**2).mean(axis=0))
    return mean


def guarded(a, b):
    # First six metrics. Forced losses are diagnostic.
    return bool(a[0] < b[0]-TOL and np.all(a[1:6] <= b[1:6]+TOL))


def indices(group):
    return [(s, *group) for s in SEEDS]


def table(results, checked, group):
    keys = indices(group)
    raw = np.stack([results[k] for k in keys])
    a = pooled(raw)
    i = ARMS.index("stable")
    j = min((n for n in range(len(ARMS)) if n != i), key=lambda n:a[n, 0])
    h = ARMS.index("ema")
    pop = POPS.index(group[-1])
    codes = np.stack([checked[k[:-1]]["codes"][:, :, pop] for k in keys])
    changed = int((codes[:, i] != codes[:, j]).sum())
    return dict(means={arm:r.tolist() for arm, r in zip(ALL, a)},
                best=ARMS[j], changed=changed,
                primary_wins=int((raw[:, i, 0] < raw[:, j, 0]-TOL).sum()),
                beats_best=guarded(a[i], a[j]), beats_ema=guarded(a[i], a[h]),
                passed=bool(guarded(a[i], a[j]) and guarded(a[i], a[h]) and changed))


def interpolation(checked, paths, summary):
    data = {}
    cuts = set()
    for g in MAIN:
        item = summary[key(g)]
        values = item["means"]
        rows = []
        for j in indices(g):
            p = checked[j[:-1]]
            grid = p["grid"]
            cuts.update(grid.ravel().tolist())
            code = p["codes"][ARMS.index(item["best"]), :, 1]
            change = (p["path_codes"][:, :, 1] != code).any((1, 2))
            rows.append((grid[:, 1], paths[j], change))
        data[g] = (rows, np.array(values[item["best"]]), np.array(values["ema"]))
    bounds = sorted(cuts)
    intervals = []
    for l, r in zip(bounds, bounds[1:]):
        if not l < (l+r)/2 < r:
            raise ArithmeticError("cannot separate two cuts numerically")
        worst, passes, leads = [], [], []
        for rows, base, ema in data.values():
            values, different = [], False
            for right, errors_, changes in rows:
                step = np.searchsorted(right, (l+r)/2)
                values.append(errors_[step])
                different |= bool(changes[step])
            score_ = pooled(np.stack(values))
            worst.append(score_[0])
            passes.append(guarded(score_, base) and guarded(score_, ema) and different)
            leads.append(bool(score_[0] < min(base[0], ema[0])-TOL))
        intervals.append(dict(window=[l, r], error=float(np.mean(worst)), by_group=worst,
                              passes=passes, leads=leads))
    # Endpoint forecasts equal those of the two neighboring open cells (freeze.py).
    best = min(intervals, key=lambda a:a["error"])
    oracle = float(np.mean([v[:, 0].min() for v in paths.values()]))
    return dict(groups=list(map(key, MAIN)), count=len(intervals), best=best,
                local=intervals[0]["error"], stable=intervals[-1]["error"],
                case_by_case=oracle, max_passes=max(sum(a["passes"]) for a in intervals),
                all_pass=[a["window"] for a in intervals if all(a["passes"])],
                all_lead=[a["window"] for a in intervals if all(a["leads"])],
                cells=intervals)


def diagnostics(checked):
    cross_names = ("cross", "ridge", "frozen", "ema", "unpaired", "stable")
    raw = np.stack([p["spectrum"] for p in checked.values()])
    spectra = {}
    for name in cross_names:
        s = raw[:, :, ARMS.index(name)]
        spectra[name] = dict(negative=int((s < -1e-10).sum()), minimum=float(s.min()),
                             removed_trace=float(np.maximum(-s, 0).sum(-1).mean()))
    norms = {}
    for name in ARMS:
        margin, moves, reassign = [], [], []
        for p in checked.values():
            i = ARMS.index(name)
            norm = np.linalg.norm(p["metrics"][i]-np.eye(4), ord=2, axis=(1, 2))
            margin.extend(norm-p["radius"])
            change = p["codes"][i] != p["codes"][0]
            moves.extend(change.any((1, 2)))
            reassign.extend(change[:, 1].sum(1))
        outside = np.array(margin) > 1e-10
        moves = np.array(moves)
        if np.any((np.array(margin) < -1e-10) & moves):
            raise ArithmeticError("contradicts the identity radius")
        norms[name] = dict(outside=int(outside.sum()), changed=int(moves.sum()),
                           outside_without_change=int((outside & ~moves).sum()),
                           fresh_changes=int(sum(reassign)))
    flips = {}
    for i, name in enumerate(ARMS):
        pairs = [(p["codes"][i], checked[(*k[:-1], "rotated")]["codes"][i])
                 for k, p in checked.items() if k[-1] == "native"]
        flips[name] = int(sum((a != b).sum() for a, b in pairs))
    return dict(spectra=spectra, radius=norms, rotated_flips=flips)


def report(cache):
    sha, checked = verify(cache)
    results, paths = score(checked)
    groups = list(product(HELD, NOISE, BASES, POPS))
    summary = {key(g):table(results, checked, g) for g in groups}
    return dict(manifest=sha, metrics=COLS, arms=ALL, primary=list(map(key, MAIN)),
                passed=all(summary[key(g)]["passed"] for g in MAIN),
                summary=summary, diagnostics=diagnostics(checked),
                interpolation=interpolation(checked, paths, summary),
                spectra={key(k):p["spectrum"].tolist() for k, p in checked.items()},
                records={key(j):v.tolist() for j, v in results.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), allow_nan=False, separators=(",", ":")))
