"""Strict-sign coverage over original objects, including equal-message collisions."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from design import ALL_PAIRS, COMMANDS, Z
from frozen import EPS, HERE, RADII, archive, cells, complete, packet

GROUPS = np.array(list(combinations(range(32), 2)))
POLICIES = ("switch", "five", "six")


def separation(n, m):
    """Largest fraction of distinct-object pairs in different message groups."""
    if not isinstance(n, int) or not isinstance(m, int) or n < 2 or m < 1:
        raise ValueError("need at least two objects and one message")
    q, r = divmod(n, m)
    lost = (m-r)*comb(q, 2)+r*comb(q+1, 2)
    return 1-lost/comb(n, 2)


def classes(table):
    """Exact counts for all commands. Intended for exact integer or tiny tables."""
    t = np.asarray(table)
    if t.ndim != 3 or min(t.shape[1:]) < 2:
        raise ValueError("expected commands by bodies by supports")
    def count(x):
        return len(np.unique(x.reshape(len(x), -1), axis=0))
    x, y = t.transpose(1, 0, 2), t.transpose(2, 0, 1)
    order = np.sign(x[:, :, :, None]-x[:, :, None, :])
    body = count(x-x[:, :, :1])
    return dict(signed_sign=(count(order), count(y)), signed_value=(body, count(y)),
                double_sign_or_value=(body, count(y-y[:, :, :1])))


def remap(t, policy):
    """Regroup a complete cube, preserving the original four cell completions."""
    if policy not in POLICIES:
        raise ValueError("unknown support policy")
    if policy == "switch":
        return t
    raw = complete(packet(Z), "support")
    pick = 4 if policy == "five" else 5
    new = np.concatenate((raw[:, :, :4], raw[:, :, pick:pick+1]), axis=2)
    labels = ((new > 0) @ np.array([16, 8, 4, 2, 1])).ravel()
    ids = np.argsort(labels, kind="stable")
    np.testing.assert_array_equal(labels[ids], np.repeat(np.arange(32), 2))
    reshaped = t.transpose(0, 2, 1, 3).reshape(32, 2, 64)
    return reshaped[:, :, ids].reshape(32, 2, 32, 2).transpose(0, 2, 1, 3)


def count_ranges(t):
    """Count all compatible signs via two nested extrema, in small blocks."""
    i, j = GROUPS.T
    result = {}
    for double in (False, True):
        total = comb(64, 2)*(comb(64, 2) if double else 64)
        multi = 16 if double else 8
        available = 0
        # For each possible body selection, form the support responses (or
        # their differences) before choosing the two hidden support signs.
        if double:
            f = (t[i, :, :, None, :]-t[j, :, None, :, :]).reshape(len(i), 32, 4, 2)
        else:
            f = t
        for start in range(0, len(f), 48):
            block = f[start:start+48]
            low, high = block.min(-1), block.max(-1)
            lo = (low[:, i]-high[:, j]).min(-1)
            hi = (high[:, i]-low[:, j]).max(-1)
            available += int(np.sum((lo > EPS) | (hi < -EPS)))*multi
        noncollision = len(f)*len(i)*multi
        result["double" if double else "signed"] = dict(
            n=total, decided=available, collisions=total-noncollision,
            other_abstentions=noncollision-available, coverage=available/total)
    return result


def pooled(rows):
    out = {}
    for k in POLICIES:
        out[k] = {}
        for metric in ("signed", "double"):
            totals = {key: sum(r[k][metric][key] for r in rows) for key in
                      ("n", "decided", "collisions", "other_abstentions")}
            n = totals["n"]
            totals.update(coverage=totals["decided"]/n,
                          ceiling=1-totals["collisions"]/n,
                          conditional=totals["decided"]/(n-totals["collisions"]))
            out[k][metric] = totals
    return out


def per_model(p):
    z = packet(Z)
    rows = []
    for radius in RADII:
        for q in COMMANDS:
            t = cells(p, radius, z[ALL_PAIRS[:, 0]], z[ALL_PAIRS[:, 1]], q).reshape(32, 32, 2, 2)
            row = {k: count_ranges(remap(t, k)) for k in POLICIES}
            rows.append(dict(radius=radius, command=q, **row))
    return dict(pooled=pooled(rows), cells=rows)


def run(cache=None):
    doc = dict(protocol=sha256((HERE/"COLLISIONS.md").read_bytes()).hexdigest(),
               separation=separation(64, 32), ceiling=separation(64, 32)**2,
               pilot=per_model(archive(HERE.parents[1]/"shared.npz")))
    if cache is not None:
        registry = (HERE.parent/"reuse"/"registry.json").read_bytes()
        if (cache/"registry.json").read_bytes() != registry:
            raise ValueError("registry mismatch")
        fits, rows = [], []
        for record in json.loads(registry)["fits"]:
            if record["name"] != "interventions":
                continue
            path = cache/("interventions_"+str(record["seed"])+".npz")
            if sha256(path.read_bytes()).hexdigest() != record["inputs"]:
                raise ValueError("cache changed")
            row = dict(seed=record["seed"], **per_model(archive(path)))
            fits.append(row)
            if row["seed"] != 1801:
                rows.extend(row["cells"])
        if len(rows) != 30:
            raise ValueError("missing development models")
        doc.update(fits=fits, transfer=pooled(rows))
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    print(json.dumps(run(cli.parse_args().cache), indent=2, allow_nan=False))
