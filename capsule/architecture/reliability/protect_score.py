"""Score new objects and certify a conditional response over every pure code pair."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from panel import HELD, NOISE, POPS, QUERY, ROOT, TRAIN, key, response
from protect import (METHODS, PAIRS, PANELS, SEEDS2, SELECT, clear_decoy, labels,
                     population, rotation)
from protect_freeze import digest, files
from controls import outer
from evaluate import COLS, TOL, errors, guarded, pooled

ALL = METHODS+("right_pair", "unpacked")


def verify(cache):
    raw = (ROOT/"gate_forecasts.json").read_bytes()
    sealed = json.loads(raw)
    if ((cache/"gate_forecasts.json").read_bytes() != raw or files() != sealed["files"]
            or list(METHODS) != sealed["methods"] or list(SELECT) != sealed["selectors"]
            or set(sealed["records"]) != set(map(key, PANELS))):
        raise ValueError("unexpected gate manifest")
    checked = {}
    for job in PANELS:
        with np.load(cache/(key(job)+".npz"), allow_pickle=False) as z:
            p = dict(z)
        if digest(p) != sealed["records"][key(job)]:
            raise ValueError("changed gate forecast "+key(job))
        checked[job] = p
    return sha256(raw).hexdigest(), checked


def true_pair(p, seed):
    which = []
    for r, cut in enumerate(p["cuts"]):
        answers = labels(p["local"][0, r], cut)
        contrast = answers != answers[:1]
        target = population(seed)[r, :, 3]
        valid = np.flatnonzero(np.all(contrast == (target != target[0])[:, None], axis=0))
        if len(valid) != 1:
            raise ValueError("true attribute is ambiguous")
        which.append(int(valid[0]))
    return PAIRS.index(tuple(which))


def certificate(p, seed, index):
    # This privileged calculation is never used to fit or choose the gate.
    q = rotation(seed, 4)
    center = p["centers"][index]
    flags = (center @ q.T)[..., 3]
    np.testing.assert_allclose(flags, np.rint(flags), atol=1e-10)
    lift = [np.flatnonzero(row > .5) for row in flags]
    rest = [np.flatnonzero(row < .5) for row in flags]
    a, b = np.indices((8, 8)).reshape(2, 64)
    z = outer(center[0, a], center[1, b]) @ p["kernel"] @ rotation(seed, 8).T
    y = z[..., 7].reshape(3, 8, 8)
    i, j, k, l = np.array(list(product(lift[0], rest[0], lift[1], rest[1]))).T
    delta = y[:, i, k]-y[:, i, l]-y[:, j, k]+y[:, j, l]
    ratio = delta/(2*(1+.25*TRAIN[:, None]))
    return [float(ratio.min()), float(ratio.max())]


def outcome(job, p):
    s = job[0]
    true = true_pair(p, s)
    oracle = len(METHODS)+true
    which = p["scores"].argmax(1)
    rate = {n:int(nr == true) for n, nr in zip(SELECT, which)}
    rate["fixed_bit"] = rate["cross"]
    rate["right_pair"] = rate["both"] = 1
    bounds = {}
    for arm, hit in rate.items():
        if hit:
            bounds[arm] = certificate(p, s, oracle if arm == "right_pair" else METHODS.index(arm))
    res = {}
    for index, name in enumerate(POPS):
        f = population(s+index*9000)
        y = response(s, clear_decoy(f), p["edges"], QUERY)
        ids = [*range(len(METHODS)), oracle]
        pred = p["pred"][ids, index] @ rotation(s, 8).T
        code = p["codes"][ids, :, index]
        raw = p["unpacked"][index] @ rotation(s, 8).T
        v = errors(pred, y, code, p["edges"])
        for arm in bounds:
            j = ALL.index(arm)
            if v[j, 6] != 0:
                raise ArithmeticError("forced zero despite a correctly protected flag")
            if bounds[arm][0] >= .5 and v[j, 5] > 0:
                raise ArithmeticError("amplitude certificate violated")
        res[name] = np.concatenate((v, errors(raw[None], y, None, p["edges"])))
    return res, dict(hit=rate, bounds=bounds, truth_index=true,
                     selection=which.tolist(), scores=p["scores"].tolist())


def summary(records, checked, g):
    keys = [(s, *g[:2]) for s in SEEDS2]
    data = np.stack([records[k][g[-1]] for k in keys])
    a = pooled(data)
    pop = POPS.index(g[-1])
    i, c = METHODS.index("stable"), METHODS.index("cross")
    j = min((n for n in range(len(METHODS)) if n != i), key=lambda n:a[n, 0])
    def compare(ref):
        changes = sum(int((checked[k]["codes"][i, :, pop] !=
                           checked[k]["codes"][ref, :, pop]).sum()) for k in keys)
        return dict(reference=ALL[ref], changed=changes, passed=bool(guarded(a[i], a[ref]) and changes),
                    wins=int((data[:, i, 0] < data[:, ref, 0]-TOL).sum()))
    comp, cross = compare(j), compare(c)
    return dict(means={arm:r.tolist() for arm, r in zip(ALL, a)},
                best=comp, direct=cross, passed=comp["passed"] and cross["passed"])


def ideal():
    cases = np.array(list(product((-1, 1), repeat=6))).reshape(64, 2, 3)
    hit = (cases[:, 0] == cases[:, 1]).sum(1)
    return dict(cases=len(hit), cross_fail=float((7.84*(2*hit-3) > 12.5).mean()),
                mean_fail=float((7.84*hit > 12.5).mean()))


def report(cache):
    sha, checked = verify(cache)
    records, diag = {}, {}
    for j in PANELS:
        records[j], diag[j] = outcome(j, checked[j])
    groups = list(product(HELD, NOISE, POPS))
    tables = {key(g):summary(records, checked, g) for g in groups}
    counts = {mode:{n:sum(d["hit"][n] for j, d in diag.items() if j[-1] == mode)
                    for n in SELECT} for mode in NOISE}
    primary = [key((layout, "independent", "new")) for layout in HELD]
    lower = [v[0] for d in diag.values() for v in d["bounds"].values()]
    return dict(manifest=sha, metrics=COLS, arms=ALL, primary=primary, ideal=ideal(),
                passed=all(tables[j]["passed"] for j in primary), selection_counts=counts,
                worst_certified_ratio=min(lower), summary=tables,
                records={key(j):{n:x.tolist() for n, x in r.items()} for j, r in records.items()},
                diagnostics={key(k):d for k, d in diag.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), allow_nan=False, separators=(",", ":")))
