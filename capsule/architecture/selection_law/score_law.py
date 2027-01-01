"""Verify the sealed predictions and then open both laws' held responses."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from lock import BASE, digest, files
from worlds import (BOUNDS, JOBS, LAWS, LAYOUTS, SCENARIOS, SEEDS,
                    attributes, clean_query, name, rotation)
from writer import ARMS, CHOICES, DIFF, FITS, PRIMARY, TOL

ALL = ARMS+("full",)
FIELDS = ("worst", "block_1", "block_2", "support", "rare", "lost")
PAIR_DIFF = DIFF[[i for i, d in enumerate(DIFF) if np.all(d[4:] == 0)], :4]
DOUBLE = np.kron(PAIR_DIFF, PAIR_DIFF)
SUPPORT = np.kron(np.eye(4), PAIR_DIFF)


def verify(cache):
    raw = (BASE/"forecasts.json").read_bytes()
    sealed = json.loads(raw)
    if (raw != (cache/"forecasts.json").read_bytes() or sealed["files"] != files()
            or sealed["arms"] != list(ARMS) or sealed["fits"] != list(FITS)
            or set(sealed["records"]) != set(map(name, JOBS))):
        raise ValueError("unexpected forecast manifest")
    checked = {}
    for job in JOBS:
        with np.load(cache/(name(job)+".npz"), allow_pickle=False) as f:
            p = dict(f)
        if digest(p) != sealed["records"][name(job)]:
            raise ValueError("changed forecast "+name(job))
        checked[job] = p
    for s, e in product(SEEDS, BOUNDS):
        a, b = [checked[(s, "repeat", e, i)] for i in LAWS]
        for k in a:
            if not np.array_equal(a[k], b[k]):
                raise ValueError("repeat exposed the hidden law")
    return sha256(raw).hexdigest(), checked


def metrics(pred, truth, active):
    if pred.ndim != 4 or pred.shape[1:] != truth.shape or truth.shape != (2, 32, 8):
        raise ValueError("two commands on two four-by-four blocks required")
    t = DOUBLE @ truth.reshape(2, 2, 16, 8)
    d = DOUBLE @ pred.reshape(-1, 2, 2, 16, 8)
    worst = np.linalg.norm(d-t, axis=-1).max((1, 3))
    signed = SUPPORT @ (pred-truth).reshape(-1, 2, 2, 16, 8)
    rmse = np.sqrt((signed**2).sum(-1).mean((1, 2, 3)))
    ideal = t[..., active]
    mask = abs(ideal) > .5
    if not (mask.sum(-1) == 9).all():
        raise ValueError("unexpected rare masks")
    obs = d[..., active][:, mask]
    rare = abs(obs-ideal[mask]).max(1)
    lost = (obs/ideal[mask] < .5).mean(1)
    return np.column_stack((worst.max(1), worst, rmse, rare, lost))


def evaluate(checked):
    if set(checked) != set(JOBS):
        raise ValueError("missing records")
    scores, writing = {}, {}
    for job, p in checked.items():
        seed, _, _, law = job
        order = attributes(seed)[1]
        dropped = np.stack([order[j, CHOICES[:, j]] for j in range(2)], axis=1)
        right = dropped == 5-law
        optimal = np.flatnonzero(right.all(1))
        if len(optimal) != 1:
            raise ArithmeticError("invalid factor map")
        idx = p["choice"]
        writing[job] = dict(dropped=dropped[idx].tolist(), success=right[idx].astype(int).tolist(),
                            choice=idx.tolist(), eligible=int(p["eligible"].sum()),
                            includes=bool(p["eligible"][optimal[0]]),
                            selected_intervention=bool(p["setting"] != 1),
                            target=p["diagnostics"].tolist(),
                            witnesses=p["witness"].tolist())
        for j, layout in enumerate(LAYOUTS):
            y = clean_query(seed, law, layout)
            pred = np.concatenate((p["prediction"][j, idx], p["full"][j:j+1]))
            scores[(*job, layout)] = metrics(pred @ rotation(seed).T, y, law)
    return scores, writing


def pooled(data):
    out = data.mean(0)
    out[:, 3] = np.sqrt((data[..., 3]**2).mean(0))
    return out


def summary(scores, writing, regime, eps, layout):
    keys = [(s, regime, eps, a) for s, a in product(SEEDS, LAWS)]
    data = np.stack([scores[(*k, layout)] for k in keys])
    choices = np.array([writing[k]["choice"] for k in keys])
    z = np.array([writing[k]["success"] for k in keys])
    keep = {n:[*map(int, z[:, j].sum(0)), int(z[:, j].all(-1).sum())]
            for j, n in enumerate(ARMS)}
    mean = pooled(data)
    i = ARMS.index(PRIMARY)
    other = min((k for k in range(len(ARMS)) if k != i), key=lambda k:mean[k, 0])

    def test(j):
        beats = mean[i, 0] < mean[j, 0]-TOL
        guards = bool(np.all(mean[i, 1:] <= mean[j, 1:]+TOL))
        changes = int((choices[:, i] != choices[:, j]).sum())
        return dict(wins=int((data[:, i, 0] < data[:, j, 0]-TOL).sum()),
                    changed=changes, passed=bool(beats and guards and changes))

    check = {n:test(j) for j, n in enumerate(ARMS) if j != i}
    needed = {ARMS[other], "direct_guard", "fixed_guard", "ridge_guard"}
    num = [writing[k]["eligible"] for k in keys]
    return dict(means={n:m.tolist() for n, m in zip(ALL, mean)}, retained=keep,
                best=ARMS[other], comparison=check, unique=num.count(1),
                eligible_counts=num, truth_eligible=sum(writing[k]["includes"] for k in keys),
                passed=bool(regime == "change" and max(num) > 1 and
                            all(check[n]["passed"] for n in needed)))


def report(cache):
    sha, row = verify(cache)
    scores, writing = evaluate(row)
    groups = list(product(SCENARIOS, BOUNDS, LAYOUTS))
    tables = {name(g):summary(scores, writing, *g) for g in groups}
    primary = [name(g) for g in groups if g[0] == "change"]
    return dict(manifest=sha, metrics=FIELDS, arms=ALL, fits=FITS, primary=primary,
                passed=all(tables[j]["passed"] for j in primary), summary=tables,
                records={name(j):v.tolist() for j, v in scores.items()},
                writing={name(j):v for j, v in writing.items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), allow_nan=False, separators=(",", ":")))
